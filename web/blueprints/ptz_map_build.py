"""The camera page and the pages that make and improve its map; logged-in users only.

Setup: plain forms and a part that htmx refreshes, so the page works without scripts,
too. Every answer is a redirect or the whole current state: the job runs in the
app, not in the page.
"""

from __future__ import annotations

from typing import Any

from flask import (
    Blueprint,
    Response,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from config import get_config
from logging_config import get_logger
from web import view_helpers
from web.blueprints.auth import login_required
from web.services import ptz_map_build_service as service
from web.services import ptz_map_learning_service as learning
from web.services import ptz_map_service

logger = get_logger(__name__)

ptz_map_build_bp = Blueprint("ptz_map_build", __name__, url_prefix="/camera-map")


def init_ptz_map_build_bp(detection_manager: Any) -> None:
    ptz_map_build_bp.detection_manager = detection_manager


def _manager() -> Any | None:
    return getattr(ptz_map_build_bp, "detection_manager", None)


@ptz_map_build_bp.route("", methods=["GET"])
@login_required
def camera_page() -> Any:
    """Live picture, map, places and birds; without a map the way to one."""
    camera_map = ptz_map_service.status(ptz_map_service.of(_manager()))
    if not camera_map["available"]:
        return redirect(url_for("ptz_map_build.camera_map_setup_page"))
    return render_template(
        "camera_page.html",
        camera_map=camera_map,
        learning=learning.available(_manager()),
        live_aspect=view_helpers.live_picture_aspect(_manager()),
        stream_source_mode=get_config().get("STREAM_SOURCE_MODE", "auto"),
        current_path="/camera-map",
    )


@ptz_map_build_bp.route("/setup", methods=["GET"])
@login_required
def camera_map_setup_page() -> Any:
    state = service.page(_manager())
    return render_template(
        "camera_map_build.html",
        build=state,
        learning=learning.available(_manager()),
    )


@ptz_map_build_bp.route("/progress", methods=["GET"])
@login_required
def camera_map_progress() -> Any:
    state = service.page(_manager())
    response = Response(render_template("partials/camera_map_build.html", build=state))
    response.headers["Cache-Control"] = "no-store"
    # Around this part the page differs from state to state (arrows, texts).
    if request.args.get("state") != _shape(state):
        response.headers["HX-Refresh"] = "true"
    return response


def _shape(state: dict[str, Any]) -> str:
    return state["job"]["state"] if state["job"] else "none"


@ptz_map_build_bp.route("/<action>", methods=["POST"])
@login_required
def camera_map_action(action: str) -> Any:
    try:
        problem = service.act(
            _manager(),
            action,
            night_allowed=request.form.get("night") == "1",
            start_over=request.form.get("start_over") == "1",
        )
    except Exception:
        logger.exception("Camera map setup: %s failed", action[:20])
        problem = service.FAILED["internal"].title
    if problem:
        flash(problem, "warning")
    return redirect(url_for("ptz_map_build.camera_map_setup_page"), code=303)


@ptz_map_build_bp.route("/view.jpg", methods=["GET"])
@login_required
def camera_map_view() -> Any:
    data = service.live_view(_manager())
    if data is None:
        return Response(status=404)
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@ptz_map_build_bp.route("/start.jpg", methods=["GET"])
@login_required
def camera_map_start_picture() -> Any:
    path = service.start_picture(_manager())
    if path is None:
        return Response(status=404)
    response: Response = send_file(path, mimetype="image/jpeg", conditional=True)
    response.headers["Cache-Control"] = "private, no-cache"
    return response


@ptz_map_build_bp.route("/learning", methods=["GET"])
@login_required
def camera_map_learning_page() -> Any:
    state = learning.page(_manager())
    if state is None:
        return redirect(url_for("ptz_map_build.camera_map_setup_page"))
    return render_template("camera_map_learning.html", learning=state)


@ptz_map_build_bp.route("/learning/<action>", methods=["POST"])
@login_required
def camera_map_learning_action(action: str) -> Any:
    try:
        message = learning.act(_manager(), action, request.form.get("id", ""))
    except Exception:
        logger.exception("Camera map learning: %s failed", action[:20])
        message = "That did not work. Please try again."
    if message:
        flash(message, "info")
    return redirect(url_for("ptz_map_build.camera_map_learning_page"), code=303)


@ptz_map_build_bp.route("/learning/<entry_id>.jpg", methods=["GET"])
@login_required
def camera_map_learned_picture(entry_id: str) -> Any:
    path = learning.picture(_manager(), entry_id)
    if path is None:
        return Response(status=404)
    response: Response = send_file(path, mimetype="image/jpeg", conditional=True)
    response.headers["Cache-Control"] = "private, no-cache"
    return response
