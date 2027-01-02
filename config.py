# config.py
import math
import os
import shutil
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv

from core.storage_budget import DEFAULT_CAPTURE_BUDGET_BYTES, recovery_headroom_bytes
from utils.settings import load_settings_yaml, save_settings_yaml

# Load environment variables from .env file once.
load_dotenv()


# Persistence for Secret Key
import secrets


def get_or_create_secret_key(config: dict[str, Any]) -> str:
    """
    Retrieves or generates a persistent secret key.
    Tries to store it in the state directory (/var/lib/watchmybirds/secret.key).
    Falls back to volatile key if filesystem is read-only or permission denied.
    """
    from pathlib import Path

    # Determine safe storage path
    # Priority: 1. OUTPUT_DIR (State Dir), 2. Local File
    output_dir = config.get("OUTPUT_DIR", "./data/output")
    secret_file = Path(output_dir) / "secret.key"

    # 1. Try to load existing
    if secret_file.exists():
        try:
            with open(secret_file) as f:
                key = f.read().strip()
                if len(key) >= 32:
                    return key
        except Exception as e:
            print(f"Warning: Could not read secret key from {secret_file}: {e}")

    # 2. Generate new
    new_key = secrets.token_hex(32)

    # 3. Try to save. Create with mode 0o600 at creation time (O_CREAT |
    # O_EXCL) so there is no window where the file exists with default
    # permissions before a follow-up chmod (TOCTOU). O_EXCL also makes a
    # concurrent first-run race safe: if another process created the file
    # first, fall back to reading theirs.
    try:
        secret_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(secret_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(new_key)
        print(f"Generated new persistent secret key at {secret_file}")
    except FileExistsError:
        try:
            existing = secret_file.read_text().strip()
            if len(existing) >= 32:
                return existing
        except Exception as e:
            import sys

            print(
                f"Warning: Could not read existing secret key from {secret_file}: {e}. Using volatile key.",
                file=sys.stderr,
            )
    except Exception as e:
        print(
            f"Warning: Could not save persistent secret key to {secret_file}: {e}. Using volatile key."
        )

    return new_key


_CONFIG = None

DEFAULTS = {
    "DEBUG_MODE": False,
    "OUTPUT_DIR": "./data/output",
    "VIDEO_SOURCE": "0",
    "LOCATION_DATA": {"latitude": 52.516, "longitude": 13.377},
    # Human-readable label for this WMB instance. Shown in the
    # appbar LED ticker so operators can tell which station they are
    # looking at when multiple browser tabs are open. Empty by default;
    # set in settings.yaml to e.g. "My Garden" and the marquee
    # picks it up on the next page reload.
    "STATION_NAME": "",
    "DETECTOR_MODEL_CHOICE": "yolo",
    # Species-classifier runtime. The detector remains unchanged; only the
    # crop classifier is selected here.
    "CLASSIFIER_BACKEND": "inat_tflite",  # "wmb_onnx" | "inat_tflite"
    "SPECIES_GEOGRAPHY_ENABLED": True,
    # Detection-confidence floor is now model-owned (read from the active
    # model_metadata.json). CONFIDENCE_THRESHOLD_DETECTION has been retired.
    "SAVE_THRESHOLD": 0.65,
    "SAVE_THRESHOLD_MODE": "auto",  # "auto" (derived from model) or "manual"
    # Non-bird OD-confidence floor for CONFIRMED. Bird detections take a
    # separate track in scoring_pipeline.py (CLS-based) and are unaffected.
    # Tightens the gate against static-bbox night triggers (marten/cat/etc.)
    # without touching long-sitter Tauben/Eichelhäher.
    "NON_BIRD_CONFIRM_THRESHOLD": 0.80,
    # When True (default), non-bird detections below NON_BIRD_CONFIRM_THRESHOLD
    # are dropped pre-persist — no DB row, no crop, no derivative files. Flip
    # to False to keep them as UNCERTAIN rows for Phase-7 static-bbox cluster
    # analysis. Has no effect on bird detections.
    "NON_BIRD_DROP_BELOW_CONFIRM": True,
    # OD class-suppression list (bridge override). When non-empty, the
    # detector drops detections of these classes BEFORE the per-class
    # threshold filter, before NMS, before save / crop / CLS / scoring.
    # Dropped detections are audited to OUTPUT_DIR/logs/suppressed-<date>.jsonl
    # one JSON line per detection. The detector loader unions this with
    # the model's `detection.suppressed_classes` YAML block (when
    # present) — both sources are additive, never subtractive. Use this
    # key as the operator-facing knob when you need to suppress a class
    # without waiting for a new HF model release. Empty list = no
    # suppression (byte-identical to pre-suppression behaviour).
    "SUPPRESS_OD_CLASSES": [],
    # Burst-cap (Filter B): max detections persisted within
    # BURST_WINDOW_SECONDS. Protects the review queue from being flooded by
    # flocks of common species (issue #32). Set MAX_DETECTIONS_PER_BURST to
    # 0 to disable.
    "MAX_DETECTIONS_PER_BURST": 100,
    "BURST_WINDOW_SECONDS": 60.0,
    # Same-bird burst suppression (Filter B2): skip persisting a detection
    # when a near-identical bbox + species was already admitted in the last
    # SAME_BIRD_BURST_WINDOW_SECONDS. Targets the "bird sits 30s at feeder,
    # gets detected every 2s, all 15 frames land in DB" pattern that
    # floods the review queue with same-bird-different-frame duplicates.
    # Disable by setting SAME_BIRD_BURST_WINDOW_SECONDS to 0.
    "SAME_BIRD_BURST_IOU": 0.6,
    "SAME_BIRD_BURST_WINDOW_SECONDS": 15.0,
    "DETECTION_INTERVAL_SECONDS": 2.0,
    "MODEL_BASE_PATH": "./data/models",
    "BBOX_QUALITY_THRESHOLD": 0.40,
    "SPECIES_CONF_THRESHOLD": 0.70,
    "UNKNOWN_SCORE_THRESHOLD": 0.60,
    "STREAM_FPS": 5.0,
    "STREAM_FPS_CAPTURE": 5.0,
    "STREAM_WIDTH_OUTPUT_RESIZE": 640,
    "DAY_AND_NIGHT_CAPTURE": True,
    "DAY_AND_NIGHT_CAPTURE_LOCATION": "Berlin",
    # Diagnostic overlay drawn over the live stream (auto-PTZ target box
    # + tracking state). Off by default; gated behind moderator auth.
    "PTZ_TRACKING_OVERLAY_ENABLED": False,
    # Homepage Review quiz. Visitor answers are notes for the owner only.
    "REVIEW_QUIZ_LOGGED_IN": True,
    "REVIEW_QUIZ_LOGGED_OUT": False,
    # OD night-pause offsets (apply when DAY_AND_NIGHT_CAPTURE is False).
    # See utils/sun_times.py for sign convention. Defaults widen the
    # active daytime window past nautical twilight: OD keeps running 30
    # min past nautical dusk (late-active species: blackbird, thrush)
    # and resumes 45 min before nautical dawn (dawn chorus: robin, wren).
    # Mode is "nautical" (sun to -12 deg) rather than "civil" (-6 deg)
    # so the active window covers the maximum useful bird-activity span;
    # IR-capable cameras still resolve birds at that light level.
    "OD_NIGHT_START_OFFSET_MIN": 30,
    "OD_NIGHT_END_OFFSET_MIN": -45,
    "OD_NIGHT_TWILIGHT_MODE": "nautical",
    # Station-adaptive gallery quality floor. The nightly sharpness job
    # hides the bottom GALLERY_QUALITY_BOTTOM_PCT percent of crops (by
    # sharpness_score) from gallery thumbnails, relative to THIS
    # station's own distribution — never a fixed pixel threshold, so it
    # stays portable across cameras/setups. 0 disables the cut entirely.
    # The floor only applies once at least GALLERY_QUALITY_MIN_SCORED
    # crops have a score, so a small/fresh station never hides birds.
    "GALLERY_QUALITY_BOTTOM_PCT": 15,
    "GALLERY_QUALITY_MIN_SCORED": 200,
    "CPU_LIMIT": 0,
    "OD_NUM_THREADS": 2,
    "CLS_NUM_THREADS": 1,
    "TELEGRAM_COOLDOWN": 3600.0,
    "EDIT_PASSWORD": "watchmybirds",
    "TELEGRAM_ENABLED": False,
    "GALLERY_DISPLAY_THRESHOLD": 0.1,
    "TELEGRAM_BOT_TOKEN": "",
    "TELEGRAM_CHAT_ID": "",
    "MQTT_ENABLED": False,
    "MQTT_HOST": "",
    "MQTT_PORT": 1883,
    "MQTT_USERNAME": "",
    "MQTT_PASSWORD": "",
    "MQTT_TLS": False,
    "MQTT_TOPIC_PREFIX": "watchmybirds",
    "MQTT_IMAGE_BASE_URL": "",
    "TELEGRAM_REPORT_TIME": "21:00",
    "TELEGRAM_MODE": "off",  # "off", "live", "daily", "interval", "new_species_only"
    "TELEGRAM_REPORT_INTERVAL_HOURS": 1,
    # Drop species from daily / interval reports when fewer than this many
    # CONFIRMED observations exist in the report window. The gallery already
    # hides single-frame uncertain detections; this stops the same low-evidence
    # species from leaking into Telegram via a single accidentally-confirmed
    # frame. 1 = keep all confirmed species; raise to 2 or 3 for stricter
    # rarity filtering.
    "TELEGRAM_MIN_CONFIRMED_OBSERVATIONS": 1,
    # Nightly aesthetic auto-tagger (CLIP-based). The scheduler in
    # web/services/aesthetic_tag_scheduler.py reads these. Time is HH:MM
    # 24h, default 02:10 (low-traffic). Disable on slim images / low-RAM
    # devices that can't load the CLIP weights (~700 MB transient).
    "AESTHETIC_TAG_ENABLED": True,
    "AESTHETIC_TAG_TIME": "02:10",
    # CPU-friendliness knobs for the in-process aesthetic tagger. Both
    # are read live in web/services/aesthetic_tag_scheduler.py and
    # surfaced to the worker via env vars (WMB_AESTHETIC_NICE,
    # WMB_AESTHETIC_TORCH_THREADS) on each run.
    #
    #   AESTHETIC_TAGGER_NICE — UNIX nice() delta applied at worker
    #     start. 0..19; higher = lower priority. 10 (default) keeps the
    #     live OD pipeline responsive on a Pi 5 with 4 cores. Set to 0
    #     to opt out (default OS scheduling).
    #
    #   AESTHETIC_TAGGER_TORCH_THREADS — caps torch.set_num_threads()
    #     in the worker. 0 = let torch decide (use all cores), 1-2 keeps
    #     headroom for OD at the cost of slower per-image CLIP
    #     inference. Defaults to 2 — on a 4-core Pi this halves CLIP's
    #     CPU footprint, leaving 2 cores for OD/CLS.
    "AESTHETIC_TAGGER_NICE": 10,
    "AESTHETIC_TAGGER_TORCH_THREADS": 2,
    # Pre-Telegram bridge cap: maximum aesthetic-score inferences per CLS
    # species during a bridge run. The bridge fills the gap between the
    # 02:10 nightly tagger and the report send (~21:00) so today's
    # detections have aesthetic scores in time. Without a cap, the bridge
    # has to score every unscored detection of the day — that takes
    # ~1.0s/image on the Pi 5 with live OD competing, which can stretch
    # the bridge run past the report-send window on busy days. Capping
    # per species (ranked by detector score, bbox quality, created_at)
    # keeps the run bounded while still giving the report a fair sample
    # across species. 0 disables the cap (scores everything). Only the
    # bridge path honours this; the nightly run still scores everything.
    "AESTHETIC_BRIDGE_PER_SPECIES_CAP": 8,
    "DEVICE_NAME": "",
    "EXIF_GPS_ENABLED": True,
    # When True, human-facing downloads (detail-modal "Download" and the
    # edit-page batch ZIP) serve a COPY with species/location/provenance
    # burned into XMP at current DB state, never touching the immutable
    # original. Off restores the verbatim-original download. Runtime
    # (live-editable in Settings), not a boot ENV like EXIF_GPS_ENABLED.
    "EXPORT_BURN_IN_METADATA": True,
    "AUTOMATIC_DELETION_ENABLED": False,
    "AUTOMATIC_DELETION_ENABLED_AT": None,
    "OLD_BIRD_PHOTOS": "keep_previews",
    "ORIGINAL_PHOTO_DAYS": 30,
    "KEEP_ANSWERED_PHOTOS_FOR_TRAINING": True,
    "MIN_FREE_SPACE_GB": 0.25,
    "BEST_ORIGINALS_PER_SPECIES": 50,
    # Nightly thinning keeps the best photos of each visit and day and
    # removes the rest, files and rows; statistics keep the removed counts.
    # A new database saves it on at creation (utils/db/connection.py); an
    # existing one stays off until the owner switches it on. Either way
    # THINNING_ENABLED_AT is stamped and only later captures are thinned.
    "THINNING_ENABLED": False,
    "THINNING_ENABLED_AT": None,
    "THINNING_PER_VISIT": 10,
    "THINNING_PER_DAY": 100,
    # Short videos of bird visits. Off after an update and on new stations;
    # their limits are fixed in core/visit_clips.py.
    "VISIT_CLIPS_ENABLED": False,
    "MOTION_DETECTION_ENABLED": False,
    "MOTION_SENSITIVITY": 500,
    # For developers, from the environment only: core/ptz_test_bird.py.
    "PTZ_TEST_BIRD_ENABLED": False,
    "CAMERA_URL": "",
    "STREAM_SOURCE_MODE": "auto",  # "auto", "relay", "direct"
    "GO2RTC_STREAM_NAME": "camera",
    "GO2RTC_API_BASE": "http://127.0.0.1:1984",
    "GO2RTC_CONFIG_PATH": "./go2rtc.yaml",
    "SPECIES_COMMON_NAME_LOCALE": "DE",
    # --- Anonymous opt-in usage heartbeat (default OFF) ---
    # See web/services/telemetry_service.py and docs/PRIVACY.md.
    # The toggle is the ONLY enable surface; there is no banner or
    # popup. Endpoint is overridable for self-hosters / privacy-paranoid
    # operators (point it at /dev/null or a self-hosted Worker).
    "telemetry_enabled": False,
    "telemetry_consent_version": 0,
    "telemetry_consent_at": "",
    # Canonical default lives in web/services/telemetry_service.DEFAULT_TELEMETRY_ENDPOINT;
    # kept as a literal here to avoid a config -> web.services import cycle. Keep in sync.
    "telemetry_endpoint": (
        "https://watchmybirds-telemetry.wmb-infra.workers.dev/v1/heartbeat"
    ),
    "telemetry_installation_id": "",  # lazily generated on first opt-in
}

RUNTIME_KEYS = {
    "SPECIES_GEOGRAPHY_ENABLED",
    "CLASSIFIER_BACKEND",
    "EXPORT_BURN_IN_METADATA",
    "AUTOMATIC_DELETION_ENABLED",
    "OLD_BIRD_PHOTOS",
    "ORIGINAL_PHOTO_DAYS",
    "KEEP_ANSWERED_PHOTOS_FOR_TRAINING",
    "MIN_FREE_SPACE_GB",
    "BEST_ORIGINALS_PER_SPECIES",
    "THINNING_ENABLED",
    "THINNING_PER_VISIT",
    "THINNING_PER_DAY",
    "VISIT_CLIPS_ENABLED",
    "SAVE_THRESHOLD",
    "SAVE_THRESHOLD_MODE",
    "NON_BIRD_CONFIRM_THRESHOLD",
    "NON_BIRD_DROP_BELOW_CONFIRM",
    "DETECTION_INTERVAL_SECONDS",
    "DAY_AND_NIGHT_CAPTURE",
    "DAY_AND_NIGHT_CAPTURE_LOCATION",
    "PTZ_TRACKING_OVERLAY_ENABLED",
    "REVIEW_QUIZ_LOGGED_IN",
    "REVIEW_QUIZ_LOGGED_OUT",
    "STREAM_FPS",
    "STREAM_FPS_CAPTURE",
    "BBOX_QUALITY_THRESHOLD",
    "SPECIES_CONF_THRESHOLD",
    "UNKNOWN_SCORE_THRESHOLD",
    "TELEGRAM_COOLDOWN",
    "EDIT_PASSWORD",
    # TELEGRAM_ENABLED is derived from TELEGRAM_MODE (see _coerce_config_types)
    # and deliberately excluded from RUNTIME_KEYS so form POSTs can't clobber
    # the derived value. The notifier still reads it, and _coerce_config_types
    # keeps it in sync whenever settings change.
    "GALLERY_DISPLAY_THRESHOLD",
    "VIDEO_SOURCE",
    "CAMERA_URL",
    "STREAM_SOURCE_MODE",
    # NEW
    "DEBUG_MODE",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "MQTT_ENABLED",
    "MQTT_HOST",
    "MQTT_PORT",
    "MQTT_USERNAME",
    "MQTT_PASSWORD",
    "MQTT_TLS",
    "MQTT_TOPIC_PREFIX",
    "MQTT_IMAGE_BASE_URL",
    "TELEGRAM_REPORT_TIME",
    "TELEGRAM_MODE",
    "TELEGRAM_REPORT_INTERVAL_HOURS",
    "TELEGRAM_MIN_CONFIRMED_OBSERVATIONS",
    "AESTHETIC_TAG_ENABLED",
    "AESTHETIC_TAG_TIME",
    "AESTHETIC_TAGGER_NICE",
    "AESTHETIC_TAGGER_TORCH_THREADS",
    "AESTHETIC_BRIDGE_PER_SPECIES_CAP",
    "DEVICE_NAME",
    "LOCATION_DATA",
    "EXIF_GPS_ENABLED",
    "MOTION_DETECTION_ENABLED",
    "MOTION_SENSITIVITY",
    "SPECIES_COMMON_NAME_LOCALE",
    # Burst-cap (Filter B) keys. Both are read live every detection cycle
    # from self.config in DetectionManager._burst_admit(), so UI changes
    # take effect on the next detection — no restart needed.
    "MAX_DETECTIONS_PER_BURST",
    "BURST_WINDOW_SECONDS",
    # STREAM_WIDTH_OUTPUT_RESIZE is read once at mount time in
    # web_interface.py, so changing it here takes effect after the
    # next restart. It's still in RUNTIME_KEYS because the Settings
    # form exposes the field — without this entry, Apply would
    # silently drop the new value even though it was committed to
    # the form. See validator in _validate_value.
    "STREAM_WIDTH_OUTPUT_RESIZE",
}

BOOT_KEYS = set(DEFAULTS.keys()) - RUNTIME_KEYS


def _load_config() -> dict[str, Any]:
    """Loads configuration from environment variables and YAML."""
    config = dict(DEFAULTS)

    # Env overrides
    if os.getenv("DEBUG_MODE") is not None:
        config["DEBUG_MODE"] = os.getenv("DEBUG_MODE")
    if os.getenv("OUTPUT_DIR") is not None:
        config["OUTPUT_DIR"] = os.getenv("OUTPUT_DIR")
    if os.getenv("VIDEO_SOURCE") is not None:
        config["VIDEO_SOURCE"] = os.getenv("VIDEO_SOURCE")
    if os.getenv("CAMERA_URL") is not None:
        config["CAMERA_URL"] = os.getenv("CAMERA_URL")
    if os.getenv("STREAM_SOURCE_MODE") is not None:
        config["STREAM_SOURCE_MODE"] = os.getenv("STREAM_SOURCE_MODE")
    if os.getenv("GO2RTC_STREAM_NAME") is not None:
        config["GO2RTC_STREAM_NAME"] = os.getenv("GO2RTC_STREAM_NAME")
    if os.getenv("GO2RTC_API_BASE") is not None:
        config["GO2RTC_API_BASE"] = os.getenv("GO2RTC_API_BASE")
    if os.getenv("GO2RTC_CONFIG_PATH") is not None:
        config["GO2RTC_CONFIG_PATH"] = os.getenv("GO2RTC_CONFIG_PATH")

    location_str = os.getenv("LOCATION_DATA")
    if location_str:
        config["LOCATION_DATA"] = location_str
    config["LOCATION_DATA_CONFIGURED"] = bool(location_str)
    if os.getenv("SPECIES_GEOGRAPHY_ENABLED") is not None:
        config["SPECIES_GEOGRAPHY_ENABLED"] = os.getenv("SPECIES_GEOGRAPHY_ENABLED")

    for key in (
        "DETECTOR_MODEL_CHOICE",
        "CLASSIFIER_BACKEND",
        "MODEL_BASE_PATH",
        "DAY_AND_NIGHT_CAPTURE_LOCATION",
        "EDIT_PASSWORD",
    ):
        if os.getenv(key) is not None:
            config[key] = os.getenv(key)

    if os.getenv("SPECIES_COMMON_NAME_LOCALE") is not None:
        config["SPECIES_COMMON_NAME_LOCALE"] = os.getenv("SPECIES_COMMON_NAME_LOCALE")

    for key in (
        "SAVE_THRESHOLD",
        "NON_BIRD_CONFIRM_THRESHOLD",
        "DETECTION_INTERVAL_SECONDS",
        "BBOX_QUALITY_THRESHOLD",
        "SPECIES_CONF_THRESHOLD",
        "UNKNOWN_SCORE_THRESHOLD",
        "STREAM_FPS",
        "STREAM_FPS_CAPTURE",
        "TELEGRAM_COOLDOWN",
        "GALLERY_DISPLAY_THRESHOLD",
        "MOTION_SENSITIVITY",
    ):
        if os.getenv(key) is not None:
            config[key] = os.getenv(key)

    if os.getenv("STREAM_WIDTH_OUTPUT_RESIZE") is not None:
        config["STREAM_WIDTH_OUTPUT_RESIZE"] = os.getenv("STREAM_WIDTH_OUTPUT_RESIZE")
    if os.getenv("DAY_AND_NIGHT_CAPTURE") is not None:
        config["DAY_AND_NIGHT_CAPTURE"] = os.getenv("DAY_AND_NIGHT_CAPTURE")
    if os.getenv("MOTION_DETECTION_ENABLED") is not None:
        config["MOTION_DETECTION_ENABLED"] = os.getenv("MOTION_DETECTION_ENABLED")
    if os.getenv("PTZ_TEST_BIRD_ENABLED") is not None:
        config["PTZ_TEST_BIRD_ENABLED"] = os.getenv("PTZ_TEST_BIRD_ENABLED")
    if os.getenv("EXIF_GPS_ENABLED") is not None:
        config["EXIF_GPS_ENABLED"] = os.getenv("EXIF_GPS_ENABLED")
    if os.getenv("TELEGRAM_ENABLED") is not None:
        config["TELEGRAM_ENABLED"] = os.getenv("TELEGRAM_ENABLED")
    for key in ("CPU_LIMIT", "OD_NUM_THREADS", "CLS_NUM_THREADS"):
        if os.getenv(key) is not None:
            config[key] = os.getenv(key)

    # Telegram Credentials from ENV
    if os.getenv("TELEGRAM_BOT_TOKEN") is not None:
        config["TELEGRAM_BOT_TOKEN"] = os.getenv("TELEGRAM_BOT_TOKEN")
    if os.getenv("TELEGRAM_CHAT_ID") is not None:
        config["TELEGRAM_CHAT_ID"] = os.getenv("TELEGRAM_CHAT_ID")
    for key in (
        "MQTT_ENABLED",
        "MQTT_HOST",
        "MQTT_PORT",
        "MQTT_USERNAME",
        "MQTT_PASSWORD",
        "MQTT_TLS",
        "MQTT_TOPIC_PREFIX",
        "MQTT_IMAGE_BASE_URL",
    ):
        if os.getenv(key) is not None:
            config[key] = os.getenv(key)
    if os.getenv("TELEGRAM_REPORT_TIME") is not None:
        config["TELEGRAM_REPORT_TIME"] = os.getenv("TELEGRAM_REPORT_TIME")
    if os.getenv("TELEGRAM_MODE") is not None:
        config["TELEGRAM_MODE"] = os.getenv("TELEGRAM_MODE")
    if os.getenv("AESTHETIC_TAG_ENABLED") is not None:
        config["AESTHETIC_TAG_ENABLED"] = os.getenv("AESTHETIC_TAG_ENABLED")
    if os.getenv("AESTHETIC_TAG_TIME") is not None:
        config["AESTHETIC_TAG_TIME"] = os.getenv("AESTHETIC_TAG_TIME")
    if os.getenv("TELEGRAM_REPORT_INTERVAL_HOURS") is not None:
        config["TELEGRAM_REPORT_INTERVAL_HOURS"] = os.getenv(
            "TELEGRAM_REPORT_INTERVAL_HOURS"
        )
    if os.getenv("TELEGRAM_MIN_CONFIRMED_OBSERVATIONS") is not None:
        config["TELEGRAM_MIN_CONFIRMED_OBSERVATIONS"] = os.getenv(
            "TELEGRAM_MIN_CONFIRMED_OBSERVATIONS"
        )
    if os.getenv("DEVICE_NAME") is not None:
        config["DEVICE_NAME"] = os.getenv("DEVICE_NAME")

    # YAML runtime overrides
    yaml_settings = load_settings_yaml(str(config["OUTPUT_DIR"]))
    if "LOCATION_DATA" in yaml_settings:
        config["LOCATION_DATA_CONFIGURED"] = True

    if (
        "MAX_FPS_DETECTION" in yaml_settings
        and "DETECTION_INTERVAL_SECONDS" not in yaml_settings
    ):
        try:
            legacy_fps = float(yaml_settings["MAX_FPS_DETECTION"])
            if legacy_fps > 0:
                config["DETECTION_INTERVAL_SECONDS"] = 1.0 / legacy_fps
        except (TypeError, ValueError):
            # Legacy YAML key unparseable; ignore and keep default.
            pass

    for key, value in yaml_settings.items():
        if key in RUNTIME_KEYS:
            config[key] = value

    config["AUTOMATIC_DELETION_ENABLED_AT"] = yaml_settings.get(
        "AUTOMATIC_DELETION_ENABLED_AT"
    )
    config["THINNING_ENABLED_AT"] = yaml_settings.get("THINNING_ENABLED_AT")

    # Telemetry keys persist via a dedicated endpoint (/api/v1/settings/telemetry)
    # and deliberately bypass RUNTIME_KEYS so the generic Settings form can't
    # touch them. But they MUST be loaded from YAML at boot — otherwise the
    # toggle "on" state is forgotten on every service restart (the loader
    # would silently drop telemetry_enabled=true from YAML, so the scheduler
    # logged "started" but never actually sent).
    for key in (
        "telemetry_enabled",
        "telemetry_endpoint",
        "telemetry_installation_id",
        "telemetry_consent_version",
        "telemetry_consent_at",
    ):
        if key in yaml_settings:
            config[key] = yaml_settings[key]

    # Legacy migration: users upgrading from pre-TELEGRAM_MODE builds have a
    # bare `TELEGRAM_ENABLED: true/false` in settings.yaml and no mode key.
    # Translate that to the closest equivalent so live alerts don't silently
    # stop after upgrade.
    #
    # Guard: only fire when `TELEGRAM_ENABLED` lives inside the YAML
    # itself. The previous version looked at any source of
    # `TELEGRAM_ENABLED` and would flip the mode to "live" on every
    # Docker rebuild where the compose file set TELEGRAM_ENABLED=True
    # via env — even after the operator had explicitly chosen
    # TELEGRAM_MODE=off in the UI (the choice persisted into YAML but
    # the old save logic dropped default values, so the mode key was
    # absent on the next boot).
    if "TELEGRAM_MODE" not in yaml_settings and "TELEGRAM_ENABLED" in yaml_settings:
        legacy_enabled = yaml_settings.get("TELEGRAM_ENABLED")
        if legacy_enabled is not None:
            config["TELEGRAM_MODE"] = "live" if _coerce_bool(legacy_enabled) else "off"

    if os.getenv("MAX_FPS_DETECTION") and not os.getenv("DETECTION_INTERVAL_SECONDS"):
        try:
            legacy_fps = float(os.getenv("MAX_FPS_DETECTION"))
            if legacy_fps > 0:
                config["DETECTION_INTERVAL_SECONDS"] = 1.0 / legacy_fps
        except (TypeError, ValueError):
            # Legacy env var unparseable; ignore and keep default.
            pass

    # One-time migration: derive CAMERA_URL from legacy VIDEO_SOURCE when needed.
    _migrate_camera_url(config)
    _coerce_config_types(config)
    # Load Persistent Secret Key (Late Binding to use populated config)
    # Allows sessions to survive restarts
    config["SECRET_KEY"] = get_or_create_secret_key(config)

    return config


def ensure_app_directories(config_dict: dict[str, Any] | None = None) -> None:
    """
    Creates necessary directories based on configuration.
    Uses relative paths by default for portability.
    """
    if config_dict is None:
        config_dict = get_config()

    dirs_to_create = [
        config_dict["OUTPUT_DIR"],
        config_dict["MODEL_BASE_PATH"],
        os.path.join(config_dict["OUTPUT_DIR"], "logs"),  # Ensure log dir exists
    ]

    for path in dirs_to_create:
        try:
            # path is relative or absolute, makedirs handles both.
            # Convert to absolute for safety/logging
            abs_path = os.path.abspath(path)
            os.makedirs(abs_path, exist_ok=True)
            # update config with absolute path to avoid ambiguity later
            # (optional, but safer if other modules do strictly path manipulations)
            # However, config object is global. Modifying it here is good.
        except Exception as e:
            # We cannot log easily here if logs dir creation fails,
            # so we print to stderr as last resort
            import sys

            print(f"CRITICAL: Failed to create directory {path}: {e}", file=sys.stderr)


def get_config() -> dict[str, Any]:
    """Returns the loaded configuration."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = _load_config()
    return _CONFIG


def probe_go2rtc(
    api_base: str = "http://127.0.0.1:1984",
    timeout_sec: float = 2.0,
) -> bool:
    """Return True if go2rtc API responds.

    Default timeout raised to 2.0s to accommodate Docker bridge-network
    DNS resolution which can take 200-500ms on first lookup.
    """
    import logging
    import urllib.request

    url = f"{api_base.rstrip('/')}/api/streams"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return resp.status == 200
    except Exception as exc:
        logging.getLogger(__name__).debug("probe_go2rtc failed for %s: %s", url, exc)
        return False


def verify_go2rtc_stream_ready(
    api_base: str = "http://127.0.0.1:1984",
    stream_name: str = "camera",
    timeout_sec: float = 2.0,
) -> bool:
    """
    Return True when go2rtc has the stream configured.

    This intentionally checks configuration presence, not active producers.
    """
    import json
    import urllib.request

    url = f"{api_base.rstrip('/')}/api/streams"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return isinstance(data, dict) and stream_name in data
    except Exception:
        return False


def go2rtc_relay_url(config: dict) -> str:
    """The camera stream as go2rtc serves it to any number of local readers."""
    from urllib.parse import urlparse

    try:
        host = urlparse(config.get("GO2RTC_API_BASE", "")).hostname or "127.0.0.1"
    except Exception:
        host = "127.0.0.1"
    return f"rtsp://{host}:8554/{config.get('GO2RTC_STREAM_NAME', 'camera')}"


def resolve_effective_sources(config: dict) -> dict:
    """
    Resolve effective runtime source for detection streaming.

    Returns keys: video_source, effective_mode, reason.
    """
    camera_url = config.get("CAMERA_URL", "")
    mode = config.get("STREAM_SOURCE_MODE", "auto")
    stream_name = config.get("GO2RTC_STREAM_NAME", "camera")
    api_base = config.get("GO2RTC_API_BASE", "http://127.0.0.1:1984")

    relay_url = go2rtc_relay_url(config)

    if mode == "relay":
        return {
            "video_source": relay_url,
            "effective_mode": "relay",
            "reason": "mode=relay (forced)",
        }
    if mode == "direct":
        return {
            "video_source": camera_url,
            "effective_mode": "direct",
            "reason": "mode=direct (forced)",
        }

    # auto mode
    if (
        camera_url
        and probe_go2rtc(api_base)
        and verify_go2rtc_stream_ready(api_base, stream_name)
    ):
        return {
            "video_source": relay_url,
            "effective_mode": "relay",
            "reason": "mode=auto, go2rtc healthy + stream configured -> relay",
        }

    if not camera_url:
        reason = "mode=auto, CAMERA_URL empty -> direct (no source)"
    elif not probe_go2rtc(api_base):
        reason = "mode=auto, go2rtc unavailable -> direct"
    else:
        reason = "mode=auto, go2rtc stream not configured -> direct"

    return {
        "video_source": camera_url,
        "effective_mode": "direct",
        "reason": reason,
    }


def ensure_go2rtc_stream_synced(config: dict, *, with_retry: bool = False) -> None:
    """Proactively sync CAMERA_URL into go2rtc before resolving stream sources.

    This breaks the chicken-and-egg problem: ``resolve_effective_sources()``
    needs go2rtc to have the stream configured, but the old post-resolve sync
    only ran when the resolver had *already* chosen relay mode – which it
    never did on a fresh image because go2rtc had an empty source list.

    Safe to call at any point; silently returns when preconditions are not met
    (no camera URL, go2rtc unreachable).

    Drift-protection: this sync also runs when ``STREAM_SOURCE_MODE=direct``.
    Even in direct mode, the browser stream page may still rely on go2rtc, so
    keeping go2rtc's upstream aligned with CAMERA_URL prevents stale sources.

    Args:
        config: The application config dict (must already be loaded/coerced).
        with_retry: If True, use retry logic for the reload call (boot path).
    """
    import logging

    log = logging.getLogger(__name__)

    camera_url = config.get("CAMERA_URL", "")

    # Nothing to sync if there is no camera URL.
    if not camera_url:
        return

    api_base = config.get("GO2RTC_API_BASE", "http://127.0.0.1:1984")

    # Only sync if go2rtc is actually reachable.
    if not probe_go2rtc(api_base):
        log.debug("ensure_go2rtc_stream_synced: go2rtc unreachable, skipping")
        return

    try:
        from utils.go2rtc_config import (
            reload_go2rtc_stream,
            reload_go2rtc_stream_with_retry,
            sync_camera_stream_source,
        )

        go2rtc_path = config.get("GO2RTC_CONFIG_PATH", "./go2rtc.yaml")
        stream_name = config.get("GO2RTC_STREAM_NAME", "camera")

        sync_ok = sync_camera_stream_source(go2rtc_path, camera_url, stream_name)
        if not sync_ok:
            log.warning(
                "go2rtc pre-sync config write returned false (path=%s)",
                go2rtc_path,
            )

        # Push the source into the running go2rtc process.
        if with_retry:
            reload_go2rtc_stream_with_retry(
                api_base=api_base,
                stream_name=stream_name,
                camera_url=camera_url,
            )
        else:
            reload_go2rtc_stream(
                api_base=api_base,
                stream_name=stream_name,
                camera_url=camera_url,
            )
    except Exception as exc:
        log.warning("go2rtc pre-sync failed: %s", exc)


def _migrate_camera_url(config: dict) -> None:
    """Derive CAMERA_URL from legacy VIDEO_SOURCE when CAMERA_URL is empty."""
    camera_url = config.get("CAMERA_URL", "")
    if camera_url:
        return

    video_source = str(config.get("VIDEO_SOURCE", "0")).strip()
    if not video_source or video_source == "0":
        return

    # Legacy relay source; try to read real camera source from go2rtc config.
    if "127.0.0.1:8554" in video_source or "localhost:8554" in video_source:
        try:
            from utils.go2rtc_config import read_camera_stream_source

            go2rtc_path = config.get("GO2RTC_CONFIG_PATH", "./go2rtc.yaml")
            stream_name = config.get("GO2RTC_STREAM_NAME", "camera")
            real_url = read_camera_stream_source(go2rtc_path, stream_name)
            if real_url:
                config["CAMERA_URL"] = real_url
        except (OSError, ImportError, KeyError):
            # go2rtc.yaml missing/unreadable; CAMERA_URL stays as configured.
            pass
        return

    config["CAMERA_URL"] = video_source


def _coerce_config_types(config: dict[str, Any]) -> None:
    """Validates and enforces expected types for core keys."""
    # Booleans
    for key in (
        "DEBUG_MODE",
        "DAY_AND_NIGHT_CAPTURE",
        "TELEGRAM_ENABLED",
        "EXIF_GPS_ENABLED",
        "MOTION_DETECTION_ENABLED",
        "PTZ_TEST_BIRD_ENABLED",
        "NON_BIRD_DROP_BELOW_CONFIRM",
        "AUTOMATIC_DELETION_ENABLED",
        "THINNING_ENABLED",
        "VISIT_CLIPS_ENABLED",
        "REVIEW_QUIZ_LOGGED_IN",
        "REVIEW_QUIZ_LOGGED_OUT",
    ):
        if key in config:
            config[key] = _coerce_bool(config.get(key))

    if config.get("OLD_BIRD_PHOTOS") not in {"keep_previews", "delete_all"}:
        config["OLD_BIRD_PHOTOS"] = "keep_previews"
    for key in PHOTO_RULE_NUMBERS:
        config[key] = photo_rule_number(key, config.get(key))
    # An unclear stored value must never release photos.
    config["KEEP_ANSWERED_PHOTOS_FOR_TRAINING"] = (
        training_keep_choice(config.get("KEEP_ANSWERED_PHOTOS_FOR_TRAINING"))
        is not False
    )

    # LOCATION_DATA: parse "lat, lon" strings into dict
    location_val = config.get("LOCATION_DATA")
    if isinstance(location_val, str):
        try:
            lat_str, lon_str = location_val.split(",")
            config["LOCATION_DATA"] = {
                "latitude": float(lat_str),
                "longitude": float(lon_str),
            }
        except Exception:
            config["LOCATION_DATA"] = DEFAULTS["LOCATION_DATA"]
            config["LOCATION_DATA_CONFIGURED"] = False
    config["SPECIES_GEOGRAPHY_ENABLED"] = _coerce_bool(
        config.get("SPECIES_GEOGRAPHY_ENABLED", True)
    )

    # VIDEO_SOURCE: int for webcams, string otherwise (startup-only per locked decision).
    source = config.get("VIDEO_SOURCE", "0")
    try:
        if str(source).isdigit():
            config["VIDEO_SOURCE"] = int(source)
    except Exception:
        config["VIDEO_SOURCE"] = source

    # STREAM_FPS / STREAM_FPS_CAPTURE: Force safe defaults if 0.0 (legacy unthrottled)
    try:
        stream_fps = float(config.get("STREAM_FPS", 5.0))
        # 0.0 is legacy "unlimited" which kills the Pi. Force to 5.0.
        config["STREAM_FPS"] = stream_fps if stream_fps > 0.1 else 5.0
    except Exception:
        config["STREAM_FPS"] = 5.0

    try:
        stream_fps_capture = float(config.get("STREAM_FPS_CAPTURE", 5.0))
        # 0.0 is legacy "unlimited". Force to 5.0.
        config["STREAM_FPS_CAPTURE"] = (
            stream_fps_capture if stream_fps_capture > 0.1 else 5.0
        )
    except Exception:
        config["STREAM_FPS_CAPTURE"] = 5.0

    # CPU_LIMIT: 0 = disabled (no cpu pinning), positive int = limit cores
    try:
        cpu_limit = int(float(config.get("CPU_LIMIT", 0)))
        config["CPU_LIMIT"] = max(0, cpu_limit)
    except Exception:
        config["CPU_LIMIT"] = 0

    for key in ("OD_NUM_THREADS", "CLS_NUM_THREADS"):
        value = config.get(key, DEFAULTS[key])
        if value is None:
            config[key] = DEFAULTS[key]
            continue
        try:
            config[key] = max(0, int(value))
        except (TypeError, ValueError, OverflowError):
            config[key] = DEFAULTS[key]

    # Numeric values
    for key in (
        "SAVE_THRESHOLD",
        "NON_BIRD_CONFIRM_THRESHOLD",
        "BBOX_QUALITY_THRESHOLD",
        "SPECIES_CONF_THRESHOLD",
        "UNKNOWN_SCORE_THRESHOLD",
        "GALLERY_DISPLAY_THRESHOLD",
    ):
        try:
            val = float(config.get(key, DEFAULTS.get(key, 0.55)))
            config[key] = max(0.0, min(1.0, val))
        except Exception:
            config[key] = DEFAULTS.get(key, 0.55)

    # Integer values
    for key in ("MOTION_SENSITIVITY",):
        try:
            val = int(float(config.get(key, DEFAULTS.get(key, 500))))
            config[key] = max(1, val)
        except Exception:
            config[key] = DEFAULTS.get(key, 500)

    # MAX_DETECTIONS_PER_BURST: 0 disables the cap, otherwise positive int.
    try:
        val = int(float(config.get("MAX_DETECTIONS_PER_BURST", 100)))
        config["MAX_DETECTIONS_PER_BURST"] = max(0, val)
    except Exception:
        config["MAX_DETECTIONS_PER_BURST"] = DEFAULTS.get(
            "MAX_DETECTIONS_PER_BURST", 100
        )

    for key in ("DETECTION_INTERVAL_SECONDS", "TELEGRAM_COOLDOWN"):
        try:
            val = float(config.get(key, DEFAULTS.get(key, 1.0)))
            config[key] = val
        except Exception:
            config[key] = DEFAULTS.get(key, 1.0)

    # BURST_WINDOW_SECONDS: positive float, fall back to default on zero/neg.
    try:
        val = float(config.get("BURST_WINDOW_SECONDS", 60.0))
        config["BURST_WINDOW_SECONDS"] = (
            val if val > 0 else DEFAULTS.get("BURST_WINDOW_SECONDS", 60.0)
        )
    except Exception:
        config["BURST_WINDOW_SECONDS"] = DEFAULTS.get("BURST_WINDOW_SECONDS", 60.0)

    # TELEGRAM_REPORT_TIME: strict HH:MM 24h format.
    report_time = config.get(
        "TELEGRAM_REPORT_TIME", DEFAULTS.get("TELEGRAM_REPORT_TIME", "21:00")
    )
    if not isinstance(report_time, str):
        report_time = str(report_time)
    report_time = report_time.strip()
    try:
        hh, mm = report_time.split(":")
        if not (len(hh) == 2 and len(mm) == 2 and hh.isdigit() and mm.isdigit()):
            raise ValueError("invalid format")
        if not (0 <= int(hh) <= 23 and 0 <= int(mm) <= 59):
            raise ValueError("out of range")
        config["TELEGRAM_REPORT_TIME"] = f"{int(hh):02d}:{int(mm):02d}"
    except Exception:
        config["TELEGRAM_REPORT_TIME"] = DEFAULTS.get("TELEGRAM_REPORT_TIME", "21:00")

    # Derive MAX_FPS_DETECTION
    interval = config.get(
        "DETECTION_INTERVAL_SECONDS", DEFAULTS["DETECTION_INTERVAL_SECONDS"]
    )
    if interval < 0.01:
        interval = 0.01  # Prevent division by zero
    config["MAX_FPS_DETECTION"] = 1.0 / interval

    try:
        config["STREAM_WIDTH_OUTPUT_RESIZE"] = int(
            float(config.get("STREAM_WIDTH_OUTPUT_RESIZE", 640))
        )
    except Exception:
        config["STREAM_WIDTH_OUTPUT_RESIZE"] = 640

    # Stream resolver keys
    camera_url = config.get("CAMERA_URL", "")
    if camera_url is None:
        camera_url = ""
    elif not isinstance(camera_url, str):
        camera_url = str(camera_url)
    camera_url = camera_url.strip()
    if camera_url.lower() in ("none", "null"):
        camera_url = ""
    config["CAMERA_URL"] = camera_url

    mode = config.get("STREAM_SOURCE_MODE", "auto")
    if isinstance(mode, str) and mode.strip().lower() in ("auto", "relay", "direct"):
        config["STREAM_SOURCE_MODE"] = mode.strip().lower()
    else:
        config["STREAM_SOURCE_MODE"] = "auto"

    stream_name = config.get("GO2RTC_STREAM_NAME", "camera")
    if isinstance(stream_name, str) and stream_name.strip():
        config["GO2RTC_STREAM_NAME"] = stream_name.strip()
    else:
        config["GO2RTC_STREAM_NAME"] = "camera"

    api_base = config.get("GO2RTC_API_BASE", "http://127.0.0.1:1984")
    if isinstance(api_base, str) and api_base.strip():
        config["GO2RTC_API_BASE"] = api_base.strip().rstrip("/")
    else:
        config["GO2RTC_API_BASE"] = "http://127.0.0.1:1984"

    go2rtc_path = config.get("GO2RTC_CONFIG_PATH", "./go2rtc.yaml")
    if isinstance(go2rtc_path, str) and go2rtc_path.strip():
        config["GO2RTC_CONFIG_PATH"] = go2rtc_path.strip()
    else:
        config["GO2RTC_CONFIG_PATH"] = "./go2rtc.yaml"

    # SPECIES_COMMON_NAME_LOCALE: uppercase, only DE, EN, or NO
    locale_val = str(config.get("SPECIES_COMMON_NAME_LOCALE", "DE")).strip().upper()
    if locale_val not in ("DE", "EN", "NO"):
        locale_val = "DE"
    config["SPECIES_COMMON_NAME_LOCALE"] = locale_val

    classifier_backend = (
        str(config.get("CLASSIFIER_BACKEND", "inat_tflite")).strip().lower()
    )
    if classifier_backend not in ("wmb_onnx", "inat_tflite"):
        classifier_backend = "inat_tflite"
    config["CLASSIFIER_BACKEND"] = classifier_backend

    # DEVICE_NAME: trimmed string, capped at 64 chars (shown in every message prefix)
    device_name = config.get("DEVICE_NAME", "")
    if device_name is None:
        device_name = ""
    elif not isinstance(device_name, str):
        device_name = str(device_name)
    config["DEVICE_NAME"] = device_name.strip()[:64]

    # TELEGRAM_MODE: restrict to the five known modes.
    mode_val = str(config.get("TELEGRAM_MODE", "off") or "off").strip().lower()
    if mode_val not in ("off", "live", "daily", "interval", "new_species_only"):
        mode_val = "off"
    config["TELEGRAM_MODE"] = mode_val

    # TELEGRAM_ENABLED is derived from mode. Any non-"off" mode implies the
    # Telegram channel is active so downstream checks (e.g. the notifier) keep
    # working. "off" disables everything; individual features below gate on
    # TELEGRAM_MODE directly so the mode decides *what* gets sent.
    config["TELEGRAM_ENABLED"] = mode_val != "off"
    config["MQTT_ENABLED"] = _coerce_bool(config.get("MQTT_ENABLED", False))
    config["MQTT_TLS"] = _coerce_bool(config.get("MQTT_TLS", False))
    try:
        config["MQTT_PORT"] = int(config.get("MQTT_PORT", 1883))
    except (TypeError, ValueError):
        config["MQTT_PORT"] = 1883
    if not 1 <= config["MQTT_PORT"] <= 65535:
        config["MQTT_PORT"] = 1883

    # TELEGRAM_REPORT_INTERVAL_HOURS: integer in [1, 24]. Used only when
    # TELEGRAM_MODE == "interval".
    try:
        interval_hours = int(float(config.get("TELEGRAM_REPORT_INTERVAL_HOURS", 1)))
    except Exception:
        interval_hours = 1
    config["TELEGRAM_REPORT_INTERVAL_HOURS"] = max(1, min(24, interval_hours))

    # TELEGRAM_MIN_CONFIRMED_OBSERVATIONS: small positive integer. Caps at 100
    # so a fat-fingered "1000" can't silently silence every alert.
    try:
        min_obs = int(float(config.get("TELEGRAM_MIN_CONFIRMED_OBSERVATIONS", 1)))
    except Exception:
        min_obs = 1
    config["TELEGRAM_MIN_CONFIRMED_OBSERVATIONS"] = max(1, min(100, min_obs))

    # AESTHETIC_TAG_ENABLED: bool. Coerce loose strings ("true"/"yes"/"1").
    # AESTHETIC_TAG_TIME: HH:MM 24h. Re-uses the same regex as
    # TELEGRAM_REPORT_TIME further down (validator path); here we just
    # normalise to a clean two-digits-each format and fall back if the
    # value is junk.
    config["AESTHETIC_TAG_ENABLED"] = _coerce_bool(
        config.get("AESTHETIC_TAG_ENABLED", True)
    )
    raw_tag_time = str(
        config.get("AESTHETIC_TAG_TIME", "")
        or DEFAULTS.get("AESTHETIC_TAG_TIME", "02:10")
    ).strip()
    try:
        hh, mm = raw_tag_time.split(":")
        if 0 <= int(hh) <= 23 and 0 <= int(mm) <= 59:
            config["AESTHETIC_TAG_TIME"] = f"{int(hh):02d}:{int(mm):02d}"
        else:
            raise ValueError
    except (ValueError, AttributeError):
        config["AESTHETIC_TAG_TIME"] = DEFAULTS.get("AESTHETIC_TAG_TIME", "02:10")


# key -> (lowest, highest, whole numbers only, default)
PHOTO_RULE_NUMBERS: dict[str, tuple[float, float, bool, float]] = {
    "ORIGINAL_PHOTO_DAYS": (7, 3650, True, 30),
    "MIN_FREE_SPACE_GB": (0.25, 1000, False, 0.25),
    "BEST_ORIGINALS_PER_SPECIES": (0, 1000, True, 50),
    "THINNING_PER_VISIT": (1, 1000, True, 10),
    "THINNING_PER_DAY": (1, 100000, True, 100),
}


def bounded_number(
    value: Any, low: float, high: float, *, integer: bool = False
) -> int | float | None:
    """Return ``value`` as a number within the bounds, or None for anything else."""
    if value is None or isinstance(value, bool):
        return None
    try:
        text = str(value).strip()
        number = int(text) if integer else float(text)
    except ValueError:
        return None
    return number if low <= number <= high else None


def training_keep_choice(value: Any) -> bool | None:
    """Return the stored choice, or None when it is not clearly on or off."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes", "y", "on"):
            return True
        if text in ("false", "0", "no", "n", "off"):
            return False
    return None


# For these a larger number keeps more photos, so a stored value above the
# range is held at the top of the range instead of falling back to the default.
_KEEPS_MORE_WHEN_LARGER = {
    "ORIGINAL_PHOTO_DAYS",
    "BEST_ORIGINALS_PER_SPECIES",
    "THINNING_PER_VISIT",
    "THINNING_PER_DAY",
}


def photo_rule_number(key: str, value: Any) -> int | float:
    """Return a stored photo-rule number, or its default when it is unusable.

    Lenient on purpose: settings.yaml and the environment can hold values the
    Settings form would reject, and a typo there must not delete photos early.
    """
    low, high, integer, default = PHOTO_RULE_NUMBERS[key]
    fallback = int(default) if integer else default
    if value is None or isinstance(value, bool):
        return fallback
    try:
        number = float(str(value).strip())
    except ValueError:
        return fallback
    if not math.isfinite(number) or number < low:
        return fallback
    if number > high:
        if key not in _KEEPS_MORE_WHEN_LARGER:
            return fallback
        number = high
    if integer and not number.is_integer():
        return fallback
    return int(number) if integer else number


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "on")
    return False


def get_settings_payload() -> dict[str, Any]:
    """Provides settings including metadata for UI/API."""
    cfg = get_config()
    yaml_settings = load_settings_yaml(str(cfg["OUTPUT_DIR"]))
    env_overrides = {key for key in DEFAULTS if os.getenv(key) is not None}
    payload = {}
    for key, default in DEFAULTS.items():
        source = "default"
        if key in yaml_settings:
            source = "yaml"
        elif key in env_overrides:
            source = "env"
        is_internal = key == "VIDEO_SOURCE"
        payload[key] = {
            "value": "" if key == "MQTT_PASSWORD" else cfg.get(key),
            "default": default,
            "source": source,
            "editable": key in RUNTIME_KEYS and not is_internal,
            "restart_required": key in BOOT_KEYS,
            "internal": is_internal,
        }
        if key == "MQTT_PASSWORD":
            payload[key]["configured"] = bool(cfg.get(key))

    runtime_video = cfg.get("VIDEO_SOURCE", "")
    runtime_mode = (
        "relay"
        if isinstance(runtime_video, str) and ":8554/" in runtime_video
        else "direct"
    )
    payload["STREAM_SOURCE_RUNTIME_VIDEO"] = {
        "value": runtime_video,
        "default": "",
        "source": "runtime",
        "editable": False,
        "restart_required": False,
        "internal": True,
    }
    payload["STREAM_SOURCE_RUNTIME_MODE"] = {
        "value": runtime_mode,
        "default": "direct",
        "source": "runtime",
        "editable": False,
        "restart_required": False,
        "internal": True,
    }

    resolved = resolve_effective_sources(cfg)
    payload["STREAM_SOURCE_EFFECTIVE_MODE"] = {
        "value": resolved.get("effective_mode", "direct"),
        "default": "direct",
        "source": "derived",
        "editable": False,
        "restart_required": False,
        "internal": True,
    }
    payload["STREAM_SOURCE_REASON"] = {
        "value": resolved.get("reason", ""),
        "default": "",
        "source": "derived",
        "editable": False,
        "restart_required": False,
        "internal": True,
    }
    return payload


def validate_runtime_updates(
    updates: dict[str, Any],
    *,
    capture_budget_bytes: int = DEFAULT_CAPTURE_BUDGET_BYTES,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Validates runtime updates and returns (valid, errors)."""
    valid = {}
    errors = {}
    for key, value in updates.items():
        if key not in RUNTIME_KEYS:
            continue
        ok, coerced = _validate_value(key, value)
        if ok:
            valid[key] = coerced
        else:
            errors[key] = "Invalid value"
    if "MIN_FREE_SPACE_GB" in valid:
        cfg = get_config()
        current = photo_rule_number("MIN_FREE_SPACE_GB", cfg.get("MIN_FREE_SPACE_GB"))
        # Leave the same capture headroom as recovery, so raising the reserve
        # does not immediately start cleanup on the next frame.
        if valid["MIN_FREE_SPACE_GB"] > current:
            try:
                free = shutil.disk_usage(str(cfg["OUTPUT_DIR"])).free
            except OSError:
                del valid["MIN_FREE_SPACE_GB"]
                errors["MIN_FREE_SPACE_GB"] = (
                    "Free space is unavailable. Try again before raising the limit."
                )
            else:
                headroom = recovery_headroom_bytes(
                    max(DEFAULT_CAPTURE_BUDGET_BYTES, capture_budget_bytes)
                )
                maximum = max(0, free - headroom) / 1024**3
                if valid["MIN_FREE_SPACE_GB"] > maximum:
                    del valid["MIN_FREE_SPACE_GB"]
                    errors["MIN_FREE_SPACE_GB"] = (
                        f"Only {int(free / 1024**3 * 10) / 10:g} GB are free right now. "
                        f"Keep free can be at most {math.floor(maximum * 100) / 100:g} GB "
                        "after leaving room to save photos. Free space first "
                        "(shorter period, then Clean up now), or choose a lower limit."
                    )
    merged = {**get_config(), **valid}
    if {"THINNING_PER_VISIT", "THINNING_PER_DAY"} & valid.keys():
        per_visit = photo_rule_number(
            "THINNING_PER_VISIT", merged.get("THINNING_PER_VISIT")
        )
        per_day = photo_rule_number("THINNING_PER_DAY", merged.get("THINNING_PER_DAY"))
        if per_day < per_visit:
            errors["THINNING_PER_DAY"] = (
                f"Photos per day must be at least Photos per visit ({per_visit:g})."
            )
    if merged.get("MQTT_ENABLED") and any(key.startswith("MQTT_") for key in updates):
        if not str(merged.get("MQTT_HOST", "")).strip():
            errors["MQTT_HOST"] = "Broker hostname is required when MQTT is enabled"
        if not str(merged.get("MQTT_IMAGE_BASE_URL", "")).strip():
            errors["MQTT_IMAGE_BASE_URL"] = (
                "Image base URL is required when MQTT is enabled"
            )
    return valid, errors


def update_runtime_settings(updates: dict[str, Any]) -> None:
    """Saves runtime settings and updates the running configuration.

    Persistence rule: an explicit user choice is ALWAYS written to
    settings.yaml — even when the value matches the default. The
    earlier "drop default values from YAML to keep it slim" heuristic
    looked clean but produced a nasty Docker-deploy regression: setting
    TELEGRAM_MODE to "off" (default) dropped the key from YAML, then
    the legacy-migration in _load_config re-derived TELEGRAM_MODE from
    a leftover TELEGRAM_ENABLED on the next boot — flipping the mode
    back to "live" ("Instant" in the UI). Writing every explicit choice
    means the user's intent survives restarts and image rebuilds.
    """
    from utils.db.connection import closing_connection

    with closing_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _persist_runtime_settings(updates)


def _persist_runtime_settings(updates: dict[str, Any]) -> None:
    cfg = get_config()
    output_dir = str(cfg["OUTPUT_DIR"])
    yaml_settings = load_settings_yaml(output_dir)
    next_yaml_settings = dict(yaml_settings)
    next_cfg = dict(cfg)
    for key, value in updates.items():
        if key not in RUNTIME_KEYS:
            continue
        next_yaml_settings[key] = value
        next_cfg[key] = value
        if key == "LOCATION_DATA":
            next_cfg["LOCATION_DATA_CONFIGURED"] = True
    if "AUTOMATIC_DELETION_ENABLED" in updates:
        from datetime import UTC, datetime

        enabled = _coerce_bool(updates["AUTOMATIC_DELETION_ENABLED"])
        previously_enabled = yaml_settings.get("AUTOMATIC_DELETION_ENABLED") is True
        if enabled and (
            not previously_enabled
            or not yaml_settings.get("AUTOMATIC_DELETION_ENABLED_AT")
        ):
            stamp = datetime.now(UTC).isoformat()
            next_yaml_settings["AUTOMATIC_DELETION_ENABLED_AT"] = stamp
            next_cfg["AUTOMATIC_DELETION_ENABLED_AT"] = stamp
    if "THINNING_ENABLED" in updates:
        from datetime import UTC, datetime

        enabled = _coerce_bool(updates["THINNING_ENABLED"])
        if enabled and (
            yaml_settings.get("THINNING_ENABLED") is not True
            or not yaml_settings.get("THINNING_ENABLED_AT")
        ):
            # Switching on never reaches back: photos captured while the
            # switch was off are not thinned later.
            stamp = datetime.now(UTC).isoformat()
            next_yaml_settings["THINNING_ENABLED_AT"] = stamp
            next_cfg["THINNING_ENABLED_AT"] = stamp
    _coerce_config_types(next_cfg)
    save_settings_yaml(next_yaml_settings, output_dir)
    cfg.update(next_cfg)


def _validate_value(key: str, value: Any) -> tuple[bool, Any]:
    if key in (
        "SPECIES_GEOGRAPHY_ENABLED",
        "DAY_AND_NIGHT_CAPTURE",
        "TELEGRAM_ENABLED",
        "MQTT_ENABLED",
        "MQTT_TLS",
        "MOTION_DETECTION_ENABLED",
        "DEBUG_MODE",
        "EXIF_GPS_ENABLED",
        "EXPORT_BURN_IN_METADATA",
        "NON_BIRD_DROP_BELOW_CONFIRM",
        "AUTOMATIC_DELETION_ENABLED",
        "THINNING_ENABLED",
        "VISIT_CLIPS_ENABLED",
        "PTZ_TRACKING_OVERLAY_ENABLED",
        "REVIEW_QUIZ_LOGGED_IN",
        "REVIEW_QUIZ_LOGGED_OUT",
    ):
        return True, _coerce_bool(value)
    if key == "MQTT_PORT":
        try:
            port = int(value)
        except (TypeError, ValueError):
            return False, None
        return (1 <= port <= 65535), port
    if key == "MQTT_HOST":
        host = str(value or "").strip()
        return (len(host) <= 253 and not any(c in host for c in "/?#@ \t\r\n")), host
    if key in ("MQTT_USERNAME", "MQTT_PASSWORD"):
        value = str(value or "")
        return len(value) <= 1024, value
    if key == "MQTT_TOPIC_PREFIX":
        prefix = str(value or "").strip().strip("/")
        return (
            bool(prefix)
            and len(prefix) <= 128
            and not any(c in prefix for c in "+#\x00\r\n")
            and all(prefix.split("/"))
        ), prefix
    if key == "MQTT_IMAGE_BASE_URL":
        base = str(value or "").strip().rstrip("/")
        if not base:
            return True, ""
        try:
            parts = urlsplit(base)
            port = parts.port
        except ValueError:
            return False, None
        return (
            parts.scheme in ("http", "https")
            and bool(parts.hostname)
            and (port is None or 1 <= port <= 65535)
            and not parts.username
            and not parts.password
            and not parts.query
            and not parts.fragment
            and "\n" not in base
            and len(base) <= 2048
        ), base
    if key == "SAVE_THRESHOLD_MODE":
        val = str(value).strip().lower() if value is not None else ""
        if val in ("auto", "manual"):
            return True, val
        return False, None
    if key == "OLD_BIRD_PHOTOS":
        return value in ("keep_previews", "delete_all"), value
    if key == "KEEP_ANSWERED_PHOTOS_FOR_TRAINING":
        choice = training_keep_choice(value)
        return choice is not None, choice
    if key in PHOTO_RULE_NUMBERS:
        low, high, integer, _default = PHOTO_RULE_NUMBERS[key]
        number = bounded_number(value, low, high, integer=integer)
        return number is not None, number
    if key in (
        "SAVE_THRESHOLD",
        "NON_BIRD_CONFIRM_THRESHOLD",
        "BBOX_QUALITY_THRESHOLD",
        "SPECIES_CONF_THRESHOLD",
        "UNKNOWN_SCORE_THRESHOLD",
        "GALLERY_DISPLAY_THRESHOLD",
    ):
        try:
            val = float(value)
        except Exception:
            return False, None
        if 0.0 <= val <= 1.0:
            return True, val
        return False, None
    if key in ("STREAM_FPS", "STREAM_FPS_CAPTURE"):
        try:
            val = float(value)
        except Exception:
            return False, None
        if val >= 0.0:
            return True, val
        return False, None
    if key in ("DETECTION_INTERVAL_SECONDS", "TELEGRAM_COOLDOWN"):
        try:
            val = float(value)
        except Exception:
            return False, None
        if val >= 0.01:  # Minimum interval of 10ms
            return True, val
        return False, None
    if key == "MAX_DETECTIONS_PER_BURST":
        try:
            val = int(float(value))
        except Exception:
            return False, None
        if val >= 0:  # 0 disables the cap
            return True, val
        return False, None
    if key == "BURST_WINDOW_SECONDS":
        try:
            val = float(value)
        except Exception:
            return False, None
        if val > 0:
            return True, val
        return False, None
    if key == "EDIT_PASSWORD":
        if isinstance(value, str):
            return True, value.strip()
        return False, None
    if key == "DAY_AND_NIGHT_CAPTURE_LOCATION":
        if isinstance(value, str) and value.strip():
            return True, value.strip()
        return False, None
    if key == "CLASSIFIER_BACKEND":
        normalized = str(value).strip().lower() if value is not None else ""
        if normalized in ("wmb_onnx", "inat_tflite"):
            return True, normalized
        return False, None
    if key == "VIDEO_SOURCE":
        # Integer string "0", "1" -> int
        # URL string "rtsp://..." -> str
        if isinstance(value, str):
            value = value.strip()
            if value.isdigit():
                return True, int(value)
            # Accept generic strings for RTSP/HTTP
            if value:
                return True, value
        elif isinstance(value, int):
            return True, value
        return False, None

    if key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        if isinstance(value, str):
            return True, value.strip()
        return True, ""  # Empty string fallback (disables feature)

    if key == "DEVICE_NAME":
        if value is None:
            return True, ""
        if isinstance(value, str):
            return True, value.strip()[:64]
        return True, str(value).strip()[:64]

    if key == "TELEGRAM_MODE":
        if not isinstance(value, str):
            return False, None
        normalized = value.strip().lower()
        if normalized in ("off", "live", "daily", "interval", "new_species_only"):
            return True, normalized
        return False, None

    if key == "TELEGRAM_REPORT_INTERVAL_HOURS":
        try:
            hours = int(float(value))
        except Exception:
            return False, None
        if 1 <= hours <= 24:
            return True, hours
        return False, None

    if key == "TELEGRAM_MIN_CONFIRMED_OBSERVATIONS":
        try:
            count = int(float(value))
        except Exception:
            return False, None
        if 1 <= count <= 100:
            return True, count
        return False, None

    if key == "AESTHETIC_TAG_ENABLED":
        return True, _coerce_bool(value)

    if key == "AESTHETIC_TAG_TIME":
        if not isinstance(value, str):
            return False, None
        cleaned = value.strip()
        if not cleaned:
            return True, DEFAULTS.get("AESTHETIC_TAG_TIME", "02:10")
        import re

        if re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", cleaned):
            return True, cleaned
        return False, None

    if key == "TELEGRAM_REPORT_TIME":
        if not isinstance(value, str):
            return False, None
        cleaned = value.strip()
        if not cleaned:
            return True, DEFAULTS.get("TELEGRAM_REPORT_TIME", "21:00")
        import re

        if re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", cleaned):
            return True, cleaned
        return False, None

    if key == "LOCATION_DATA":
        # Handle "lat, lon" string or dict
        if isinstance(value, str):
            try:
                parts = [float(x.strip()) for x in value.split(",")]
                if len(parts) == 2:
                    lat, lon = parts
                    # Basic Geo-Coordinate Validation
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        return True, {"latitude": lat, "longitude": lon}
            except (TypeError, ValueError):
                # Malformed "lat, lon" string; treat as invalid.
                pass
        elif isinstance(value, dict) and "latitude" in value and "longitude" in value:
            try:
                lat = float(value["latitude"])
                lon = float(value["longitude"])
                if -90 <= lat <= 90 and -180 <= lon <= 180:
                    return True, {"latitude": lat, "longitude": lon}
            except (TypeError, ValueError):
                # Dict fields not numeric; treat as invalid.
                pass
        return False, None

    if key == "MOTION_SENSITIVITY":
        try:
            val = int(float(value))
            return True, max(1, val)
        except Exception:
            return False, None

    if key == "CAMERA_URL":
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned.lower() in ("none", "null"):
                cleaned = ""
            return True, cleaned
        if value is None:
            return True, ""
        return True, ""

    if key == "STREAM_SOURCE_MODE":
        if isinstance(value, str) and value.strip().lower() in (
            "auto",
            "relay",
            "direct",
        ):
            return True, value.strip().lower()
        return False, None

    if key == "SPECIES_COMMON_NAME_LOCALE":
        if isinstance(value, str):
            normalized = value.strip().upper()
            if normalized in ("DE", "EN", "NO"):
                return True, normalized
        return False, None

    if key == "STREAM_WIDTH_OUTPUT_RESIZE":
        # Accept int, numeric string, or empty string (= "full resolution",
        # coerced to the default 640 to keep the downstream consumer
        # happy — the feature advertised as "Empty = full" is not wired
        # up anywhere; it falls back to default).
        if value is None or (isinstance(value, str) and not value.strip()):
            return True, DEFAULTS.get("STREAM_WIDTH_OUTPUT_RESIZE", 640)
        try:
            width = int(float(value))
        except Exception:
            return False, None
        if 160 <= width <= 7680:  # reasonable bounds: QQVGA to 8K
            return True, width
        return False, None

    return False, None


# Backward-compatible alias
def load_config() -> dict[str, Any]:
    """Alias for legacy code; returns the shared configuration."""
    return get_config()


# ---------------------------------------------------------------------------
# Save-threshold resolution (auto / manual)
# ---------------------------------------------------------------------------

# Constant offset above the model's detection floor in Auto mode.
# Locked to 0.10 so the rule does not quietly shift with each release.
SAVE_THRESHOLD_AUTO_OFFSET = 0.10


def effective_save_threshold(cfg: dict, detector_default_conf: float | None) -> float:
    """Return the save-threshold value the DetectionManager should apply.

    Mode resolution:
      - cfg["SAVE_THRESHOLD_MODE"] == "manual": honours cfg["SAVE_THRESHOLD"].
      - cfg["SAVE_THRESHOLD_MODE"] == "auto" (default): derived from the
        model's own detection floor as (conf_default + 0.10), clipped to
        [0, 1]. Falls back to cfg["SAVE_THRESHOLD"] when no detector
        instance is available yet (startup race before the first detector
        init).

    Unknown mode strings fall through to the "auto" path so a broken
    setting never blocks the pipeline.
    """
    mode = str(cfg.get("SAVE_THRESHOLD_MODE", "auto")).strip().lower()
    manual_val = float(cfg.get("SAVE_THRESHOLD", 0.65))

    if mode == "manual":
        return manual_val

    # Auto mode
    if detector_default_conf is None:
        # Detector not ready yet -> cannot derive; use last persisted value.
        return manual_val

    derived = float(detector_default_conf) + SAVE_THRESHOLD_AUTO_OFFSET
    if derived < 0.0:
        return 0.0
    if derived > 1.0:
        return 1.0
    return derived


if __name__ == "__main__":
    from pprint import pprint

    pprint(get_config())
