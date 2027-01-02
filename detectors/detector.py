# ------------------------------------------------------------------------------
# Detector Module for Object Detection (Modularized, ONNX Runtime)
# detectors/detector.py
# ------------------------------------------------------------------------------
import json
import os
import time
from typing import Any

import cv2
import numpy as np

from config import DEFAULTS, get_config
from core.technical_storage import LOG_FILE_BYTES
from logging_config import get_logger
from utils.model_downloader import (
    ensure_model_files,
    load_latest_identifier,
    resolve_active_precision_artefacts,
)
from utils.onnx_runtime import onnxruntime

config = get_config()
logger = get_logger(__name__)

HF_BASE_URL = "https://huggingface.co/arminfabritzek/WatchMyBirds-Models/resolve/main/object_detection"

# Local-override env var: when set, skips HF download and loads ONNX + labels
# from <dir>/best.onnx, <dir>/labels.json, optional <dir>/model_metadata.json.
LOCAL_MODEL_ENV_VAR = "WMB_OBJECT_DETECTION_LOCAL_PATH"

# Precision values accepted by the detector loader. fp32 is the reference
# path; int8_qdq walks the QDQ fallback list from latest_models.json until
# one of the ONNX files loads successfully on the host's ORT version.
PRECISION_FP32 = "fp32"
PRECISION_INT8_QDQ = "int8_qdq"
PRECISION_VALUES = (PRECISION_FP32, PRECISION_INT8_QDQ)

# Output-format identifier. The detector only supports YOLOX raw output now;
# legacy FasterRCNN post-NMS models (last-axis 6, 29-species 20250810 release)
# are no longer loadable. Startup auto-cleanup in
# utils.model_downloader.prune_legacy_fasterrcnn_models removes FasterRCNN
# artefacts before the detector initializes so the HF autofetch then pulls
# the current YOLOX latest.
OUTPUT_FORMAT_YOLOX_RAW = "yolox_raw"

# Default inference thresholds (F1-optimal on the original Tiny val split).
# model_metadata.json/inference_thresholds overrides these per variant.
YOLOX_DEFAULT_CONF_THR = 0.15
YOLOX_DEFAULT_IOU_THR = 0.50

# Required class token in labels for a YOLOX-style model. Enforced by the
# Model-Compatibility-Guard so a stale 29-species labels.json (cannot happen
# via HF after the FasterRCNN removal, but could still occur via LOCAL_PATH
# override on a misconfigured developer machine) is rejected loudly rather
# than silently misclassifying every bird as non-bird.
YOLOX_REQUIRED_BIRD_LABEL = "bird"

# Optional class token. A model with this class lets the station discard every
# frame that shows a person; without it nothing is known about persons.
PERSON_CLASS_NAME = "person"


def _normalize_class_names(raw_labels: dict | list) -> dict[str, str]:
    """Normalize labels payload to dict[str, str].

    Accepts:
      - dict {"0": "bird", ...}     (dict-style labels.json)
      - list ["bird", "squirrel", ...]   (list-style YOLOX labels.json)

    The 29-species FasterRCNN labels.json historically used dict form. The
    dict branch is retained so LOCAL_PATH overrides with dict-form labels
    still parse — the Model-Compatibility-Guard catches the class-set
    mismatch further downstream.
    """
    if isinstance(raw_labels, dict):
        return {str(k): str(v) for k, v in raw_labels.items()}
    if isinstance(raw_labels, list):
        return {str(i): str(v) for i, v in enumerate(raw_labels)}
    raise ValueError(
        f"Unsupported labels.json format: expected dict or list, got {type(raw_labels).__name__}"
    )


def _load_local_model_files(local_dir: str) -> tuple[str, str, str | None]:
    """Return (weights_path, labels_path, metadata_path_or_None) for LOCAL_PATH override."""
    weights = os.path.join(local_dir, "best.onnx")
    labels = os.path.join(local_dir, "labels.json")
    metadata = os.path.join(local_dir, "model_metadata.json")
    if not os.path.isdir(local_dir):
        raise FileNotFoundError(
            f"{LOCAL_MODEL_ENV_VAR} is set to '{local_dir}' but that directory does not exist."
        )
    if not os.path.exists(weights):
        raise FileNotFoundError(
            f"{LOCAL_MODEL_ENV_VAR} directory '{local_dir}' is missing 'best.onnx'."
        )
    if not os.path.exists(labels):
        raise FileNotFoundError(
            f"{LOCAL_MODEL_ENV_VAR} directory '{local_dir}' is missing 'labels.json'."
        )
    return weights, labels, metadata if os.path.exists(metadata) else None


def _detect_output_format(
    session: onnxruntime.InferenceSession, class_names: dict[str, str]
) -> str:
    """Verify the ONNX output matches the YOLOX raw layout.

    YOLOX raw output: 3D tensor with last axis == 5 + len(labels), holding
    [cx, cy, w, h, obj, cls_0..cls_{C-1}] per detection.

    The legacy FasterRCNN post-NMS layout (last axis 6) is no longer
    supported. If such a model is detected we fail loudly with a migration
    hint — the startup cleanup in utils.model_downloader removes legacy
    artefacts before init, so reaching this branch means a manual LOCAL_PATH
    override is pointing at a stale release.
    """
    outputs = session.get_outputs()
    if len(outputs) != 1:
        raise ValueError(
            f"Unsupported ONNX: expected 1 output tensor, got {len(outputs)}."
        )
    shape = outputs[0].shape
    if len(shape) != 3:
        raise ValueError(
            f"Unsupported ONNX output rank {len(shape)} (shape={shape}); expected 3."
        )
    last_dim = shape[-1]
    num_classes = len(class_names)
    if isinstance(last_dim, int) and last_dim == 5 + num_classes:
        return OUTPUT_FORMAT_YOLOX_RAW
    if isinstance(last_dim, int) and last_dim == 6:
        raise ValueError(
            "Legacy FasterRCNN post-NMS model detected (last-axis 6). This "
            "release supports YOLOX raw output only. Remove the legacy "
            "artefacts from the model directory and restart — the autofetch "
            "will pull the current YOLOX latest from HuggingFace."
        )
    raise ValueError(
        f"Unrecognized ONNX output shape {shape} with {num_classes} labels; "
        f"expected last-dim {5 + num_classes} (YOLOX)."
    )


def _assert_yolox_labels_compatible(class_names: dict[str, str]) -> None:
    """Model-Compatibility-Guard.

    The pipeline assumes exactly one OD class named 'bird' and a small number
    of non-bird classes. A stale 29-species labels.json loaded via LOCAL_PATH
    override would silently make every bird class be treated as non-bird
    (CLS skipped, od_class_name -> species) — this guard rejects that
    configuration loudly at load time.
    """
    names = {v for v in class_names.values()}
    if YOLOX_REQUIRED_BIRD_LABEL not in names:
        raise ValueError(
            f"Detector model incompatible: expected YOLOX-style locator with a "
            f"'{YOLOX_REQUIRED_BIRD_LABEL}' class, got {len(names)} labels "
            f"({sorted(names)[:5]}{'...' if len(names) > 5 else ''}) without "
            f"'{YOLOX_REQUIRED_BIRD_LABEL}'. Make sure the deployed model is a "
            f"current YOLOX-locator release, not a legacy 29-species model."
        )


# ------------------------------------------------------------------------------
# Base Detection Model Interface
# ------------------------------------------------------------------------------
class BaseDetectionModel:
    def detect(
        self, frame: np.ndarray, confidence_threshold: float | None = None
    ) -> list[dict[str, Any]]:
        """Perform detection on *frame*.

        Returns a list of detection dicts, each carrying at least
        ``confidence``, ``class_name`` and bbox keys. An empty list means no
        detections. Implementations decide whether ``confidence_threshold`` is
        honoured or sourced from model metadata.
        """
        raise NotImplementedError


# ------------------------------------------------------------------------------
# ONNX Runtime Model Wrapper
# ------------------------------------------------------------------------------
class ONNXDetectionModel(BaseDetectionModel):
    def __init__(self, debug=False):
        """
        Initialize the ONNX Runtime model.
        """
        self.debug = debug
        self.num_threads = int(
            config.get("OD_NUM_THREADS", DEFAULTS["OD_NUM_THREADS"]) or 0
        )
        session_options = onnxruntime.SessionOptions()
        if self.num_threads > 0:
            session_options.intra_op_num_threads = self.num_threads
            session_options.inter_op_num_threads = 1

        local_dir = os.environ.get(LOCAL_MODEL_ENV_VAR)
        metadata_path = None
        self.active_precision = PRECISION_FP32
        self.precision_load_path = None
        self.precision_fallback_attempts = []
        if local_dir:
            self.model_path, self.labels_path, metadata_path = _load_local_model_files(
                local_dir
            )
            self.model_id = f"local:{os.path.basename(os.path.normpath(local_dir))}"
            logger.info(
                f"Loading detector from local override path: {local_dir} "
                f"({LOCAL_MODEL_ENV_VAR} set)"
            )
        else:
            model_dir = os.path.join(config["MODEL_BASE_PATH"], "object_detection")
            self.model_path, self.labels_path = ensure_model_files(
                HF_BASE_URL, model_dir, "weights_path_onnx", "labels_path"
            )
            ident = load_latest_identifier(model_dir)
            self.model_id = ident if ident else os.path.basename(self.model_path)
            candidate_metadata = os.path.join(model_dir, "model_metadata.json")
            if os.path.exists(candidate_metadata):
                metadata_path = candidate_metadata

            # If latest_models.json declares active_precision = int8_qdq for
            # this model, swap the fp32 weights for the first QDQ candidate
            # that exists on disk. If none exist or all fail to load, we
            # fall back to fp32 with a loud warning so the service keeps
            # detecting birds while the operator fixes the registry.
            try:
                precision_info = resolve_active_precision_artefacts(model_dir)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    f"Could not resolve precision artefacts: {exc}. "
                    f"Falling back to fp32."
                )
                precision_info = None
            if precision_info is not None:
                self.active_precision = precision_info["requested_precision"]
                if precision_info["load_candidates"]:
                    # Try each QDQ candidate until one loads. Keep fp32 as
                    # the last-resort safety net.
                    tried = []
                    chosen = None
                    for candidate in precision_info["load_candidates"]:
                        if not os.path.exists(candidate):
                            tried.append((candidate, "missing_on_disk"))
                            continue
                        try:
                            _probe = onnxruntime.InferenceSession(
                                candidate,
                                sess_options=session_options,
                                providers=["CPUExecutionProvider"],
                            )
                        except Exception as exc:
                            tried.append((candidate, f"load_failed: {exc}"))
                            continue
                        # Probe loaded — discard it and keep the path; the
                        # real session is created below to keep the rest of
                        # the init path unchanged.
                        del _probe
                        chosen = candidate
                        break
                    self.precision_fallback_attempts = tried
                    if chosen is not None:
                        self.model_path = chosen
                        self.precision_load_path = chosen
                        logger.info(
                            f"Active precision: {self.active_precision} "
                            f"(loaded {os.path.basename(chosen)})"
                        )
                    else:
                        logger.warning(
                            f"Active precision was requested as "
                            f"{self.active_precision!r} but no candidate "
                            f"loaded on this ORT build: {tried}. Falling "
                            f"back to fp32."
                        )
                        self.active_precision = PRECISION_FP32

        # Initialize ONNX Runtime session.
        try:
            self.session = onnxruntime.InferenceSession(
                self.model_path,
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            logger.info(
                "OD inference threads: %s", self.num_threads or "runtime default"
            )
            self.input_name = self.session.get_inputs()[0].name
            logger.info(
                f"ONNX model loaded from {self.model_path} using CPUExecutionProvider"
            )
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}", exc_info=True)
            raise

        self.input_size = ONNXDetectionModel.get_model_input_size(self.session)

        # Load class names.
        raw_labels = None
        if os.path.exists(self.labels_path):
            try:
                with open(self.labels_path) as f:
                    raw_labels = json.load(f)
            except Exception as e:
                logger.error(
                    f"Error loading labels from {self.labels_path}: {e}", exc_info=True
                )
        else:
            logger.warning(
                f"Label JSON file not found at {self.labels_path}. Using default class name."
            )
        self.class_names = (
            _normalize_class_names(raw_labels) if raw_labels is not None else {}
        )

        # Verify ONNX shape + class compatibility. YOLOX raw is the only
        # supported layout after the FasterRCNN removal.
        self.output_format = _detect_output_format(self.session, self.class_names)
        _assert_yolox_labels_compatible(self.class_names)

        # Load thresholds from model_metadata.json (set by the pin endpoint
        # when variants are switched). Falls back to default constants when
        # metadata is absent.
        self.conf_threshold_default = YOLOX_DEFAULT_CONF_THR
        self.iou_threshold_default = YOLOX_DEFAULT_IOU_THR
        # Per-class confidence thresholds (v2-coco and later). Empty dict
        # / None ndarray means "use the scalar default for every class" —
        # byte-identical to pre-per-class behaviour on 5-class models.
        self.conf_per_class_name: dict[str, float] = {}
        self.conf_per_class_id: np.ndarray | None = None
        # Class suppression: classes listed here are dropped pre-NMS,
        # pre-save, pre-CLS, pre-scoring. Model-owned via YAML
        # `detection.suppressed_classes`, with `SUPPRESS_OD_CLASSES` in
        # OUTPUT_DIR/settings.yaml as bridge override. Empty = no
        # suppression (byte-identical to pre-suppression behaviour).
        self.suppressed_classes: frozenset[str] = frozenset()
        self.suppressed_class_ids: frozenset[int] = frozenset()
        # Min bbox size in input-space pixels. Drops tiny edge-artifact
        # boxes (v2-coco emits 1.5x1.6px corner detections at conf
        # 0.4-0.55, v2-coco quirk). Default 8.0 = 1.25% of 640.
        self.min_bbox_size_px: float = 8.0
        if metadata_path and os.path.exists(metadata_path):
            try:
                with open(metadata_path) as f:
                    meta = json.load(f)
                thresholds = meta.get("inference_thresholds", {}) or {}
                self.conf_threshold_default = float(
                    thresholds.get("confidence", self.conf_threshold_default)
                )
                self.iou_threshold_default = float(
                    thresholds.get("iou_nms", self.iou_threshold_default)
                )
                self._load_per_class_thresholds(thresholds, metadata_path)
                self._load_suppression_and_size_filters(thresholds, metadata_path)
                logger.info(
                    f"Loaded thresholds from {metadata_path}: "
                    f"conf={self.conf_threshold_default}, iou={self.iou_threshold_default}"
                )
            except Exception as e:
                logger.warning(
                    f"Failed to load thresholds from {metadata_path}: {e}. Using defaults."
                )

        logger.info(
            f"Detector output format: {self.output_format} with {len(self.class_names)} labels"
        )

        self.inference_error_count = 0

        # Warm-up (optional, but good practice)
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        dummy_path = os.path.join(base_dir, "assets", "static_placeholder.jpg")

        # Check if file exists before trying to load (for better error msg)
        if not os.path.exists(dummy_path):
            logger.warning(f"Warm-up image not found at expected path: {dummy_path}")
        else:
            # Try to load
            dummy_image = cv2.imread(dummy_path)
            if dummy_image is not None:
                try:
                    self.detect(dummy_image, 0.5)  # Warm-up call
                    logger.info(f"Model warm-up successful using {dummy_path}")
                except Exception as e:
                    logger.error(f"Model warm-up failed: {e}", exc_info=True)
            else:
                logger.warning(
                    f"cv2.imread failed to load image at {dummy_path} (File exists, size: {os.path.getsize(dummy_path)} bytes)"
                )

    def _load_per_class_thresholds(
        self, thresholds: dict[str, Any], metadata_path: str
    ) -> None:
        """Build the per-class threshold ndarray from the metadata block.

        Reads ``inference_thresholds.confidence_per_class`` (dict
        ``class_name -> float``) and maps it via ``self.class_names``
        (``class_id_str -> class_name``) into a numpy array indexed by
        class id, so the post-process filter is a single vectorised
        ``cls_scores > thr_array[cls_ids]`` op.

        Classes missing from the per-class block fall back to the scalar
        ``self.conf_threshold_default``. An empty / missing block leaves
        ``self.conf_per_class_id = None`` so the scalar code path stays
        byte-identical for 5-class models.
        """
        raw = thresholds.get("confidence_per_class") or {}
        if not isinstance(raw, dict) or not raw:
            return

        # Filter to numeric values in [0, 1] — the generator already does
        # this, but the detector is the security boundary for any
        # hand-edited model_metadata.json on the deploy target.
        clean: dict[str, float] = {}
        for name, value in raw.items():
            try:
                v = float(value)
            except (TypeError, ValueError):
                logger.warning(
                    "Per-class threshold for %r in %s is not numeric (%r); ignoring.",
                    name,
                    metadata_path,
                    value,
                )
                continue
            if not (0.0 <= v <= 1.0):
                logger.warning(
                    "Per-class threshold for %r in %s is %s, outside [0, 1]; ignoring.",
                    name,
                    metadata_path,
                    v,
                )
                continue
            clean[str(name)] = v

        if not clean:
            return

        n = len(self.class_names)
        if n == 0:
            return
        arr = np.full(n, self.conf_threshold_default, dtype=np.float32)
        applied: dict[str, float] = {}
        for idx_str, name in self.class_names.items():
            v = clean.get(name)
            if v is None:
                continue
            try:
                arr[int(idx_str)] = v
            except (ValueError, IndexError):
                logger.warning(
                    "class_names key %r could not be mapped to an array index; ignoring.",
                    idx_str,
                )
                continue
            applied[name] = v

        if not applied:
            return

        self.conf_per_class_name = applied
        self.conf_per_class_id = arr
        logger.info(
            "Per-class confidence thresholds active: %s (fallback for unlisted: %.3f)",
            applied,
            self.conf_threshold_default,
        )

    def _load_suppression_and_size_filters(
        self, thresholds: dict[str, Any], metadata_path: str
    ) -> None:
        """Load class-suppression set + min-bbox-size filter from metadata.

        Reads ``inference_thresholds.suppressed_classes`` (list[str]) and
        ``inference_thresholds.min_bbox_size_px`` (float, default 8.0)
        from the regenerated ``model_metadata.json``. Unions the YAML
        suppression list with the ``SUPPRESS_OD_CLASSES`` key from
        ``OUTPUT_DIR/settings.yaml`` so an operator can turn on
        suppression without waiting for a YAML release.
        """
        # YAML-side suppression list
        raw_yaml = thresholds.get("suppressed_classes") or []
        if isinstance(raw_yaml, list):
            yaml_set = {str(x).strip().lower() for x in raw_yaml if isinstance(x, str)}
        else:
            logger.warning(
                "suppressed_classes in %s is not a list (%r); ignoring.",
                metadata_path,
                type(raw_yaml).__name__,
            )
            yaml_set = set()

        # Settings.yaml override (bridge period until the training
        # pipeline ships the YAML block). Both sources union — never
        # subtract from one via the other; suppression is additive on
        # purpose.
        settings_set: set[str] = set()
        try:
            settings_raw = get_config().get("SUPPRESS_OD_CLASSES") or []
            if isinstance(settings_raw, list):
                settings_set = {
                    str(x).strip().lower()
                    for x in settings_raw
                    if isinstance(x, str) and str(x).strip()
                }
            elif isinstance(settings_raw, str) and settings_raw.strip():
                # Tolerate a comma-separated string just in case
                # someone hand-edits settings.yaml that way.
                settings_set = {
                    s.strip().lower() for s in settings_raw.split(",") if s.strip()
                }
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Failed to read SUPPRESS_OD_CLASSES from config: %s; ignoring.",
                exc,
            )

        effective = frozenset(yaml_set | settings_set)
        if effective:
            self.suppressed_classes = effective
            self.suppressed_class_ids = frozenset(
                int(idx)
                for idx, name in self.class_names.items()
                if name.lower() in effective
            )
            source = (
                "yaml+settings"
                if (yaml_set and settings_set)
                else ("yaml" if yaml_set else "settings")
            )
            logger.info(
                "Suppressed OD classes active: %s (source: %s)",
                sorted(self.suppressed_classes),
                source,
            )

        # Min bbox size filter
        raw_min = thresholds.get("min_bbox_size_px")
        if raw_min is not None:
            try:
                v = float(raw_min)
                if v >= 0:
                    self.min_bbox_size_px = v
            except (TypeError, ValueError):
                logger.warning(
                    "min_bbox_size_px=%r in %s is not numeric; keeping default %.1f.",
                    raw_min,
                    metadata_path,
                    self.min_bbox_size_px,
                )
        if self.min_bbox_size_px > 0:
            logger.info(
                "Min bbox size filter: %.1f px (input-space)",
                self.min_bbox_size_px,
            )

    def _audit_suppressed(
        self,
        boxes_xywh: "np.ndarray",
        cls_ids: "np.ndarray",
        cls_scores: "np.ndarray",
        scale: float,
        original_width: int,
        original_height: int,
    ) -> None:
        """Append one JSON line per suppressed detection to the audit log.

        Path: ``OUTPUT_DIR/logs/suppressed-<UTC day>.jsonl``. One file per day,
        because the lines tell when people were there: each file is deleted
        after 14 days (``core.technical_storage``) and takes no more lines at
        5 MB. The directory is created on first write. Each line is a self-contained JSON
        object with timestamp, class name, OD confidence, bboxes in
        both input-space and original-frame coordinates, and frame
        dimensions. Failure to write is logged but never raised — audit
        loss must not crash detection.
        """
        try:
            import datetime as _dt
            import json as _json

            # Re-read OUTPUT_DIR live each call rather than relying on the
            # module-level `config` dict, which is captured once at import
            # time. Tests that monkeypatch the singleton via get_config()
            # need this fresh read; production paths see no difference.
            output_dir = get_config().get("OUTPUT_DIR") or "."
            log_dir = os.path.join(output_dir, "logs")
            os.makedirs(log_dir, exist_ok=True)
            now = _dt.datetime.now(_dt.UTC)
            ts = now.isoformat()
            log_path = os.path.join(log_dir, f"suppressed-{now:%Y-%m-%d}.jsonl")
            if os.path.exists(log_path) and os.path.getsize(log_path) >= LOG_FILE_BYTES:
                return
            with open(log_path, "a", encoding="utf-8") as fh:
                for i in range(len(boxes_xywh)):
                    cx, cy, w, h = (float(v) for v in boxes_xywh[i])
                    x1_in = cx - w / 2.0
                    y1_in = cy - h / 2.0
                    x2_in = cx + w / 2.0
                    y2_in = cy + h / 2.0
                    x1_o = int(max(0.0, min(original_width, x1_in / scale)))
                    y1_o = int(max(0.0, min(original_height, y1_in / scale)))
                    x2_o = int(max(0.0, min(original_width, x2_in / scale)))
                    y2_o = int(max(0.0, min(original_height, y2_in / scale)))
                    class_id = int(cls_ids[i])
                    name = self.class_names.get(str(class_id), str(class_id))
                    entry = {
                        "ts": ts,
                        "class": name,
                        "class_id": class_id,
                        "od_confidence": float(cls_scores[i]),
                        "bbox_xyxy_input": [
                            round(x1_in, 2),
                            round(y1_in, 2),
                            round(x2_in, 2),
                            round(y2_in, 2),
                        ],
                        "bbox_xyxy_orig": [x1_o, y1_o, x2_o, y2_o],
                        "scale": round(float(scale), 6),
                        "frame_dims": [int(original_height), int(original_width)],
                        "reason": "suppressed_classes",
                    }
                    fh.write(_json.dumps(entry) + "\n")
        except Exception as exc:
            logger.warning("Failed to write suppression audit log: %s", exc)

    @property
    def person_class_id(self) -> int | None:
        """Index of the model's person class, or None if it has none."""
        for idx, name in self.class_names.items():
            if name.strip().lower() == PERSON_CLASS_NAME:
                return int(idx)
        return None

    @property
    def person_threshold(self) -> float:
        """The model's own confidence threshold for persons."""
        class_id = self.person_class_id
        if class_id is None or self.conf_per_class_id is None:
            return float(self.conf_threshold_default)
        return float(self.conf_per_class_id[class_id])

    def _person_score(self, raw: np.ndarray) -> float | None:
        """Highest person score in the raw output; None without a person class.

        Reads the person column of every box, also where another class scores
        higher: a person behind a bird must count too. Boxes below the size
        filter are the model's known edge artifacts and are left out, as they
        are for every other class.
        """
        class_id = self.person_class_id
        if class_id is None:
            return None
        if raw.ndim == 3:
            raw = raw[0]
        if self.min_bbox_size_px > 0:
            raw = raw[
                (raw[:, 2] >= self.min_bbox_size_px)
                & (raw[:, 3] >= self.min_bbox_size_px)
            ]
        if raw.shape[0] == 0:
            return 0.0
        return float((raw[:, 4] * raw[:, 5 + class_id]).max())

    @staticmethod
    def get_model_input_size(session):
        """Gets the model's expected input size from the ONNX session."""
        input_shape = session.get_inputs()[0].shape
        return (input_shape[2], input_shape[3])

    # --------------------------------------------------------------------
    # YOLOX preprocess / postprocess
    # --------------------------------------------------------------------
    def preprocess_image_yolox(
        self, img: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Letterbox-resize to (input_size, input_size), BGR, float32, no /255.

        Pads top-left with 114 (matches YOLOX training pipeline and the
        pipeline-repo reference implementation).
        """
        input_height, input_width = self.input_size
        h, w = img.shape[:2]
        scale = min(input_width / w, input_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((input_height, input_width, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized  # top-left padding
        chw = padded.transpose(2, 0, 1).astype(np.float32)  # BGR -> CHW
        return chw[None, ...], img, scale

    def postprocess_output_yolox(
        self,
        raw: np.ndarray,
        scale: float,
        original_width: int,
        original_height: int,
        conf_threshold: float,
        iou_threshold: float,
    ) -> list[dict[str, Any]]:
        """Decode YOLOX raw output [1, N, 5+C] into detection dicts.

        Assumes decode_in_inference=True at export time, so xywh is already in
        input-pixel coordinates (no grid/stride decoding needed).
        """
        # raw: (1, N, 5+C) or (N, 5+C)
        if raw.ndim == 3:
            raw = raw[0]
        boxes_xywh = raw[:, 0:4]
        obj_conf = raw[:, 4:5]
        cls_probs = raw[:, 5:]
        scores = obj_conf * cls_probs  # (N, C)
        cls_ids = scores.argmax(axis=1)
        cls_scores = scores.max(axis=1)

        # ---- Filter 1: class suppression (pre per-class threshold) ----
        # Hard-drop detections whose class is in self.suppressed_class_ids.
        # Audit-log each dropped detection BEFORE removing it so we keep
        # a forensic trail (Privacy: this is the only record we keep of
        # the existence of, e.g., person detections).
        # IMPORTANT: this runs BEFORE the per-class threshold filter so
        # even high-confidence detections never reach NMS/save/CLS.
        #
        # Audit floor: only emit JSONL entries for detections at or above
        # the model's scalar conf_threshold_default. Without this, the
        # argmax stage produces a suppressed entry for *every* anchor
        # whose top class is suppressed — including 1e-06 noise — and
        # the audit log blows up to millions of lines per hour. The
        # drop itself is still unconditional; only the forensic record
        # is gated on a plausible detection.
        if self.suppressed_class_ids:
            suppressed_mask = np.isin(cls_ids, list(self.suppressed_class_ids))
            if np.any(suppressed_mask):
                audit_mask = suppressed_mask & (
                    cls_scores >= self.conf_threshold_default
                )
                if np.any(audit_mask):
                    self._audit_suppressed(
                        boxes_xywh[audit_mask],
                        cls_ids[audit_mask],
                        cls_scores[audit_mask],
                        scale,
                        original_width,
                        original_height,
                    )
                keep_mask = ~suppressed_mask
                boxes_xywh = boxes_xywh[keep_mask]
                cls_ids = cls_ids[keep_mask]
                cls_scores = cls_scores[keep_mask]
                if cls_ids.size == 0:
                    return []

        # ---- Filter 2: minimum bbox size (input-space pixels) ----
        # Drops v2-coco's top-left tiny-box edge artifact (1.5x1.6 px
        # at conf 0.4-0.55). Configurable via `min_bbox_size_px`; 0
        # disables. No audit log — these are model-internal noise we
        # do not want to retain a record of.
        if self.min_bbox_size_px > 0 and cls_ids.size > 0:
            big_enough = (boxes_xywh[:, 2] >= self.min_bbox_size_px) & (
                boxes_xywh[:, 3] >= self.min_bbox_size_px
            )
            boxes_xywh = boxes_xywh[big_enough]
            cls_ids = cls_ids[big_enough]
            cls_scores = cls_scores[big_enough]
            if cls_ids.size == 0:
                return []

        # ---- Filter 3: per-class / scalar confidence threshold ----
        # Applied AFTER argmax (one class chosen per box) and BEFORE
        # NMS. With conf_per_class_id=None we fall back to the scalar
        # conf_threshold so 5-class models behave byte-identical to the
        # pre-per-class code path. The scalar conf_threshold stays the
        # NMS score_threshold below — that is harmless: NMS only
        # filters *candidate* boxes, and any box that passed the
        # per-class keep mask is by definition above its class
        # threshold and so above the (lower or equal) scalar floor too.
        if self.conf_per_class_id is not None:
            keep = cls_scores > self.conf_per_class_id[cls_ids]
        else:
            keep = cls_scores > conf_threshold
        if not np.any(keep):
            return []
        boxes_xywh = boxes_xywh[keep]
        cls_ids = cls_ids[keep]
        cls_scores = cls_scores[keep]

        # xywh (centre) -> xyxy
        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
        x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0
        y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        # Per-class NMS via cv2.dnn.NMSBoxes (expects xywh with top-left origin).
        # Offset boxes per-class so NMS effectively runs per-class.
        max_coord = max(original_width, original_height, *self.input_size) + 1
        offsets = cls_ids.astype(np.float32) * float(max_coord)
        boxes_for_nms = boxes_xyxy.copy()
        boxes_for_nms[:, 0] += offsets
        boxes_for_nms[:, 1] += offsets
        boxes_for_nms[:, 2] += offsets
        boxes_for_nms[:, 3] += offsets
        nms_xywh = np.stack(
            [
                boxes_for_nms[:, 0],
                boxes_for_nms[:, 1],
                boxes_for_nms[:, 2] - boxes_for_nms[:, 0],
                boxes_for_nms[:, 3] - boxes_for_nms[:, 1],
            ],
            axis=1,
        ).tolist()
        # NMS score-threshold: when per-class is active, a per-class kept
        # box might have a score below the scalar conf_threshold (e.g.
        # person@0.32 when scalar is 0.30 — fine; or person@0.32 when
        # scalar is set to 0.40 — needs the lower NMS floor so the
        # per-class filter remains authoritative). Use the floor of all
        # active class thresholds as the NMS gate so the per-class keep
        # mask above is never second-guessed.
        if self.conf_per_class_id is not None:
            nms_score_threshold = float(self.conf_per_class_id.min())
        else:
            nms_score_threshold = conf_threshold
        indices = cv2.dnn.NMSBoxes(
            nms_xywh, cls_scores.tolist(), nms_score_threshold, iou_threshold
        )
        if isinstance(indices, tuple) or len(indices) == 0:
            return []
        indices = np.array(indices).flatten()

        detections = []
        for i in indices:
            x1_orig = float(boxes_xyxy[i, 0]) / scale
            y1_orig = float(boxes_xyxy[i, 1]) / scale
            x2_orig = float(boxes_xyxy[i, 2]) / scale
            y2_orig = float(boxes_xyxy[i, 3]) / scale
            # Clip and order
            x1_clip = int(max(0.0, min(original_width, min(x1_orig, x2_orig))))
            y1_clip = int(max(0.0, min(original_height, min(y1_orig, y2_orig))))
            x2_clip = int(max(0.0, min(original_width, max(x1_orig, x2_orig))))
            y2_clip = int(max(0.0, min(original_height, max(y1_orig, y2_orig))))
            detections.append(
                {
                    "class": int(cls_ids[i]),
                    "confidence": float(cls_scores[i]),
                    "x1": x1_clip,
                    "y1": y1_clip,
                    "x2": x2_clip,
                    "y2": y2_clip,
                }
            )
        return detections

    # --------------------------------------------------------------------
    # YOLOX detect()
    # --------------------------------------------------------------------
    def detect(
        self, frame: np.ndarray, confidence_threshold: float | None = None
    ) -> list[dict[str, Any]]:
        """Run YOLOX inference on *frame*.

        ``confidence_threshold`` is accepted for backwards compatibility with
        callers that still pass a value, but it is IGNORED. The active
        threshold always comes from the model's metadata
        (``self.conf_threshold_default``, loaded from
        ``model_metadata.json``). Per-variant calibration is authoritative;
        the previous ``max(user, model)`` hybrid silently ceiling'd Tiny
        (0.15) and S (0.30) with the old default 0.65 and destroyed the
        calibrated operating point.
        """
        del confidence_threshold  # unused, kept in signature for back-compat
        self.last_stage_timings_ms: dict[str, float] = {}
        # Stays None if anything below fails: unchecked is not "no person".
        self.last_person_score: float | None = None
        detection_info_list = []
        try:
            started = time.perf_counter()
            processed_image, original_image, scale = self.preprocess_image_yolox(frame)
            original_height, original_width = original_image.shape[:2]
            inference_started = time.perf_counter()
            outputs = self.session.run(None, {self.input_name: processed_image})
            inference_finished = time.perf_counter()
            detections = self.postprocess_output_yolox(
                outputs[0],
                scale,
                original_width,
                original_height,
                self.conf_threshold_default,
                self.iou_threshold_default,
            )

            person_score = self._person_score(outputs[0])

            self.inference_error_count = 0

            for detection in detections:
                class_id = detection["class"]
                label = self.class_names.get(str(int(class_id)), "unknown")
                detection_info_list.append(
                    {
                        "class_name": label,
                        "confidence": detection["confidence"],
                        "x1": int(detection["x1"]),
                        "y1": int(detection["y1"]),
                        "x2": int(detection["x2"]),
                        "y2": int(detection["y2"]),
                    }
                )

            self.last_stage_timings_ms = {
                "preprocess": (inference_started - started) * 1000,
                "inference": (inference_finished - inference_started) * 1000,
                "postprocess": (time.perf_counter() - inference_finished) * 1000,
            }
            self.last_person_score = person_score

        except Exception as e:
            self.inference_error_count += 1
            logger.debug(
                f"Error during ONNX inference: {e} (Error count: {self.inference_error_count})"
            )
            if self.inference_error_count >= 3:
                logger.error(
                    "Persistent inference errors encountered. Consider restarting the application."
                )
                return []
            return []

        return detection_info_list


# ------------------------------------------------------------------------------
# Detector Class (Modularized)
# ------------------------------------------------------------------------------
class Detector:
    def __init__(self, model_choice="yolo", debug=False):
        """
        Loads the detection model.
        """
        self.debug = debug
        self.model_choice = model_choice.lower()
        if self.model_choice == "yolo":
            self.model = ONNXDetectionModel(debug=debug)
            self.model_id = getattr(self.model, "model_id", "")
        else:
            raise ValueError(f"Unsupported model choice: {self.model_choice}")

    def detect_objects(self, frame, confidence_threshold=0.5, save_threshold=0.8):
        """
        Runs object detection on a frame.
        Returns a tuple: (object_detected, original_frame, detection_info_list)
        """
        original_frame = frame.copy()
        detection_info_list = self.model.detect(frame, confidence_threshold)
        object_detected = any(
            det["confidence"] >= save_threshold for det in detection_info_list
        )
        return object_detected, original_frame, detection_info_list
