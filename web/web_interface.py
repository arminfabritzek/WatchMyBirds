import logging
import os
import secrets
from pathlib import Path

from flask import (
    Flask,
    Response,
    g,
    request,
    session,
)
from flask_compress import Compress

from config import (
    get_config,
)
from utils.review_metadata import (
    BBOX_REVIEW_CORRECT,
    BBOX_REVIEW_WRONG,
    REVIEW_STATUS_CONFIRMED_BIRD,
)
from web.blueprints.auth import auth_bp
from web.security import safe_log_value as _slv
from web.services import (
    gallery_service,
    live_connection_service,
    species_board_service,
    ticker_stats_service,
)


def create_web_interface(detection_manager, system_monitor=None):

    logger = logging.getLogger(__name__)

    config = get_config()

    output_dir = config["OUTPUT_DIR"]
    EDIT_PASSWORD = config["EDIT_PASSWORD"]
    logger.info(
        "Loaded EDIT_PASSWORD: %s",
        "***"
        if EDIT_PASSWORD
        and EDIT_PASSWORD not in ["watchmybirds", "SECRET_PASSWORD", "default_pass"]
        else "<Not Set or Default>",
    )

    if not EDIT_PASSWORD or EDIT_PASSWORD in [
        "watchmybirds",
        "SECRET_PASSWORD",
        "default_pass",
    ]:
        logger.warning(
            "EDIT_PASSWORD not set securely in .env or settings.yaml. Access might be restricted or insecure."
        )

    try:
        from web.services import backup_restore_service

        backup_restore_service.clear_restart_marker(output_dir)
    except Exception as e:
        logger.debug(f"Could not clear restart marker: {e}")

    from web import view_helpers

    _species_locale = config.get("SPECIES_COMMON_NAME_LOCALE", "DE")
    view_helpers.init_common_names(_species_locale)

    project_root = os.path.dirname(os.path.dirname(__file__))
    template_folder = os.path.join(project_root, "templates")
    server = Flask(__name__, template_folder=template_folder)
    species_board = species_board_service.SpeciesBoardService()
    ticker_stats = ticker_stats_service.TickerStats(
        species_keys=species_board.species_keys
    )
    server.extensions["species_board"] = species_board
    server.extensions["ticker_stats"] = ticker_stats
    server.extensions["live_connections"] = live_connection_service.LiveConnections()
    server.extensions["video_feeds"] = live_connection_service.LiveConnections(
        live_connection_service.MAX_VIDEO_FEEDS
    )

    Compress(server)
    server.config["COMPRESS_MIMETYPES"] = ["text/html", "application/json"]

    server.jinja_env.globals["wikipedia_species_url"] = (
        gallery_service.get_species_wikipedia_url
    )
    server.jinja_env.globals["REVIEW_STATUS_CONFIRMED_BIRD"] = (
        REVIEW_STATUS_CONFIRMED_BIRD
    )
    server.jinja_env.globals["BBOX_REVIEW_CORRECT"] = BBOX_REVIEW_CORRECT
    server.jinja_env.globals["BBOX_REVIEW_WRONG"] = BBOX_REVIEW_WRONG
    server.jinja_env.globals["build_current_detection_payload"] = (
        view_helpers.build_current_detection_payload
    )

    server.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024 * 1024

    def _load_or_create_secret_key(key_file: Path) -> str:

        if key_file.exists():
            return key_file.read_text().strip()
        key = secrets.token_hex(32)
        key_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return key_file.read_text().strip()
        with os.fdopen(fd, "w") as fh:
            fh.write(key)
        return key

    secret_key_path = Path(output_dir) / ".flask_secret_key"
    server.secret_key = os.environ.get(
        "FLASK_SECRET_KEY"
    ) or _load_or_create_secret_key(secret_key_path)
    server.config["PERMANENT_SESSION_LIFETIME"] = 28800

    server.config["SESSION_COOKIE_HTTPONLY"] = True
    server.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    from utils.deploy_info import read_build_metadata as _read_build_metadata

    _footer_meta = _read_build_metadata()
    _footer_commit = (
        "" if _footer_meta["git_commit"] == "Unknown" else _footer_meta["git_commit"]
    )
    _footer_build_date = (
        ""
        if _footer_meta["build_date"] == "Unknown"
        else _footer_meta["build_date"][:10]
    )

    @server.context_processor
    def inject_security_context():
        from web.services import auth_service as _auth
        from web.services import settings_service, storage_service

        if "_csrf_token" not in session:
            session["_csrf_token"] = secrets.token_hex(32)

        is_authenticated = bool(session.get("authenticated"))
        warn = is_authenticated and _auth.is_default_password()
        return {
            "warn_default_password": warn,
            "setup_password_required": _auth.should_require_password_setup(),
            "csrf_token": session["_csrf_token"],
            "is_authenticated": is_authenticated,
            "can_moderate": is_authenticated,
            "photo_deletion_defaults": storage_service.deletion_defaults(),
            "photo_saving_state": storage_service.saving_state(detection_manager)
            if is_authenticated
            else {},
            "retention_update_notice": (
                is_authenticated
                and request.path
                in {"/", "/gallery", "/species", "/settings", "/admin/review", "/trash"}
                and settings_service.take_retention_update_notice()
            ),
            "station_name": str(config.get("STATION_NAME", "")),
            "ticker_dashboard_stats": (
                g.ticker_dashboard_stats
                if hasattr(g, "ticker_dashboard_stats")
                else ticker_stats.stats()
            ),
            "footer_commit": _footer_commit,
            "footer_build_date": _footer_build_date,
        }

    _CSRF_EXEMPT_PATHS = frozenset()

    @server.before_request
    def check_csrf_token():
        if request.method in ("GET", "HEAD", "OPTIONS"):
            return
        if request.path in _CSRF_EXEMPT_PATHS:
            return

        token = request.form.get("_csrf_token") or request.headers.get("X-CSRF-Token")
        if not token or token != session.get("_csrf_token"):
            from flask import abort

            abort(403)

    server.register_blueprint(auth_bp)

    from web.blueprints.api_v1 import init_api_v1

    def _on_runtime_settings_applied(valid_updates: dict) -> None:

        if "SPECIES_COMMON_NAME_LOCALE" in valid_updates:
            view_helpers.refresh_common_names(
                valid_updates["SPECIES_COMMON_NAME_LOCALE"]
            )
        if any(key.startswith("MQTT_") for key in valid_updates):
            mqtt_service = getattr(detection_manager, "mqtt_detection_service", None)
            if mqtt_service is not None:
                mqtt_service.settings_changed()

    init_api_v1(
        server,
        detection_manager,
        system_monitor=system_monitor,
        on_runtime_settings_applied=_on_runtime_settings_applied,
    )

    from web.blueprints.media import media_bp

    server.register_blueprint(media_bp)

    from web.blueprints.onvif_ingest import onvif_ingest_bp

    server.register_blueprint(onvif_ingest_bp)

    from web.blueprints.cameras import cameras_bp, init_cameras_bp

    init_cameras_bp(detection_manager=detection_manager)
    server.register_blueprint(cameras_bp)

    from web.blueprints.system import init_system_bp, system_bp

    init_system_bp(detection_manager=detection_manager)
    server.register_blueprint(system_bp)

    from web.blueprints.ptz_map import init_ptz_map_bp, ptz_map_bp

    init_ptz_map_bp(detection_manager)
    server.register_blueprint(ptz_map_bp)

    from web.blueprints.ptz_map_build import init_ptz_map_build_bp, ptz_map_build_bp

    init_ptz_map_build_bp(detection_manager)
    server.register_blueprint(ptz_map_build_bp)

    from web.blueprints.stream import init_stream_bp, stream_bp

    init_stream_bp(detection_manager=detection_manager)
    server.register_blueprint(stream_bp)

    from web.blueprints.pages import pages_bp

    server.register_blueprint(pages_bp)

    from web.blueprints.gallery import gallery_bp, init_gallery_bp

    init_gallery_bp(detection_manager=detection_manager)
    server.register_blueprint(gallery_bp)

    from web.blueprints.trash import trash_bp

    server.register_blueprint(trash_bp)

    from web.blueprints.live_stream import live_stream_bp

    server.register_blueprint(live_stream_bp)

    from web.blueprints.review import review_bp

    server.register_blueprint(review_bp)

    from web.blueprints.analytics import analytics_bp

    server.register_blueprint(analytics_bp)

    from web.blueprints.backup import backup_bp, init_backup_bp

    init_backup_bp(detection_manager)
    server.register_blueprint(backup_bp)

    from web.blueprints.moderation import moderation_bp

    server.register_blueprint(moderation_bp)

    from utils.deploy_info import read_build_metadata

    _build_meta = read_build_metadata()

    from web.blueprints.canonical_dataset import (
        canonical_dataset_bp,
        init_canonical_dataset_bp,
    )

    init_canonical_dataset_bp(output_dir=output_dir)
    server.register_blueprint(canonical_dataset_bp)

    from web.blueprints.human_labels import (
        human_labels_bp,
        init_human_labels_bp,
    )

    init_human_labels_bp(
        output_dir=output_dir,
        app_version=str(_build_meta.get("app_version") or ""),
    )
    server.register_blueprint(human_labels_bp)

    from web.blueprints.retention import retention_bp

    server.register_blueprint(retention_bp)

    from web.blueprints.storage import storage_bp

    server.register_blueprint(storage_bp)

    from web.blueprints.index import index_bp, init_index_bp

    init_index_bp(detection_manager=detection_manager)
    server.register_blueprint(index_bp)

    security_logger = logging.getLogger("security.access")

    _LOG_SKIP_PREFIXES = (
        "/assets/",
        "/favicon",
        "/uploads/",
        "/api/review-thumb/",
        "/api/thumb/",
        "/api/v1/health",
        "/api/v1/weather/",
        "/api/v1/system/versions",
        "/api/v1/system/diagnostics",
        "/api/v1/public/go2rtc/health",
        "/api/v1/cameras",
        "/healthz",
        "/logs",
        "/api/v1/system/backup/status",
        "/api/v1/system/backup/format/status",
        "/api/v1/system/backup/format/devices",
        "/api/v1/system/updates/status",
        "/api/v1/system/updates/check",
        "/api/v1/models/detector",
        "/api/v1/models/classifier",
    )

    @server.after_request
    def record_usage(response: "Response") -> "Response":
        from web.services.telemetry_service import record_web_response

        record_web_response(
            request.endpoint, request.method, response.status_code,
            bool(session.get("authenticated")),
        )
        return response

    @server.after_request
    def log_request(response):
        if not request.path.startswith(_LOG_SKIP_PREFIXES):
            authenticated = session.get("authenticated")

            is_routine_get = (
                authenticated
                and request.method == "GET"
                and 200 <= response.status_code < 300
            )
            log_fn = security_logger.debug if is_routine_get else security_logger.info
            log_fn(
                "%s %s %s ip=%s user=%s",
                _slv(request.method),
                _slv(request.path),
                response.status_code,
                _slv(request.remote_addr),
                "authenticated" if authenticated else "anonymous",
            )
        return response

    @server.after_request
    def set_security_headers(response):
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

        host = request.host.split(":")[0]
        go2rtc_origin = f"http://{host}:1984"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; "
            "font-src 'self'; "
            "img-src 'self' data: blob:; "
            f"connect-src 'self' {go2rtc_origin}; "
            f"frame-src 'self' {go2rtc_origin}; "
            "frame-ancestors 'none';"
        )
        return response

    return server
