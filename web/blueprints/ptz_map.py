"""Routes of the live camera map; logged-in users only.

The map picture can show neighbouring property, so not even its existence is
visible to visitors.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flask import Blueprint, Response, jsonify, request, send_file

from logging_config import get_logger
from web import view_helpers
from web.blueprints.auth import login_required
from web.security import error_response as _error_response
from web.services import ptz_map_service, ptz_test_bird_service

logger = get_logger(__name__)

ptz_map_bp = Blueprint("ptz_map", __name__, url_prefix="/api/v1/ptz-map")


def init_ptz_map_bp(detection_manager: Any) -> None:
    ptz_map_bp.ptz_map = ptz_map_service.of(detection_manager)
    ptz_map_bp.test_bird = getattr(detection_manager, "test_bird", None)


def _ptz_map() -> Any | None:
    return getattr(ptz_map_bp, "ptz_map", None)


@ptz_map_bp.route("/status", methods=["GET"])
@login_required
def ptz_map_status() -> Any:
    try:
        return jsonify({"status": "success", **ptz_map_service.status(_ptz_map())})
    except Exception as exc:
        return _error_response("Camera map status failed", exc)


@ptz_map_bp.route("/overview.jpg", methods=["GET"])
@login_required
def ptz_map_overview() -> Any:
    path = ptz_map_service.overview_image(_ptz_map())
    if path is None or not path.is_file():
        return jsonify({"status": "error", "message": "No camera map"}), 404
    response: Response = send_file(path, mimetype="image/jpeg", conditional=True)
    # The address carries the map id; shared caches must not keep the picture.
    response.headers["Cache-Control"] = "private, max-age=86400"
    return response


@ptz_map_bp.route("/go", methods=["POST"])
@login_required
def ptz_map_go() -> Any:
    """Drive to a point of the map picture, given as fractions of its size, or zoom in
    on the drawn ``area``."""
    data = request.get_json(silent=True) or {}
    map_id, x, y = data.get("map_id"), data.get("x"), data.get("y")
    if data.get("area") is not None:
        area = ptz_map_service.parse_area(data["area"])
        if not isinstance(map_id, str) or area is None:
            return jsonify({"status": "error", "message": "Choose an area"}), 400
        return _drive_answer(lambda m: ptz_map_service.zoom_to(m, map_id, area))
    if not isinstance(map_id, str) or not all(
        isinstance(value, int | float) and not isinstance(value, bool)
        for value in (x, y)
    ):
        return jsonify({"status": "error", "message": "Choose a spot"}), 400
    return _drive_answer(lambda m: ptz_map_service.drive_to(m, map_id, x, y))


@ptz_map_bp.route("/home", methods=["POST"])
@login_required
def ptz_map_home() -> Any:
    return _drive_answer(ptz_map_service.drive_home)


@ptz_map_bp.route("/stop", methods=["POST"])
@login_required
def ptz_map_stop() -> Any:
    return _drive_answer(ptz_map_service.stop_drive)


@ptz_map_bp.route("/places", methods=["POST"])
@login_required
def ptz_map_save_place() -> Any:
    """Save the current view, or drive to the drawn ``area`` and save that."""
    data = request.get_json(silent=True) or {}
    map_id, name, area = data.get("map_id"), data.get("name"), data.get("area")
    schedule = ptz_map_service.parse_schedule(data)
    if not isinstance(map_id, str) or not isinstance(name, str) or schedule is None:
        return _bad_place()
    if area is not None:
        area = ptz_map_service.parse_area(area)
        if area is None:
            return _bad_place()
    return _drive_answer(
        lambda m: ptz_map_service.save_place(m, map_id, name, schedule, area)
    )


@ptz_map_bp.route("/places/<place_id>/visit", methods=["POST"])
@login_required
def ptz_map_visit_place(place_id: str) -> Any:
    return _drive_answer(lambda m: ptz_map_service.visit_place(m, place_id))


@ptz_map_bp.route("/places/<place_id>", methods=["POST"])
@login_required
def ptz_map_update_place(place_id: str) -> Any:
    schedule = ptz_map_service.parse_schedule(request.get_json(silent=True) or {})
    if schedule is None:
        return _bad_place()
    return _drive_answer(lambda m: ptz_map_service.update_place(m, place_id, schedule))


@ptz_map_bp.route("/places/<place_id>", methods=["DELETE"])
@login_required
def ptz_map_remove_place(place_id: str) -> Any:
    return _drive_answer(lambda m: ptz_map_service.remove_place(m, place_id))


@ptz_map_bp.route("/waiting-place", methods=["POST"])
@login_required
def ptz_map_waiting_place() -> Any:
    """Choose Home: a ``place``, null for the wide view of the map, or the
    ``current_view``, which is saved as a place first."""
    data = request.get_json(silent=True) or {}
    place_id, map_id = data.get("place"), data.get("map_id")
    if not isinstance(map_id, str):
        return jsonify({"status": "error", "message": "Choose a place"}), 400
    if data.get("current_view") is True:
        return _drive_answer(lambda m: ptz_map_service.wait_at_current_view(m, map_id))
    if "place" not in data or not (place_id is None or isinstance(place_id, str)):
        return jsonify({"status": "error", "message": "Choose a place"}), 400
    return _drive_answer(
        lambda m: ptz_map_service.choose_waiting_place(m, map_id, place_id)
    )


@ptz_map_bp.route("/patrol", methods=["POST"])
@login_required
def ptz_map_patrol() -> Any:
    enabled = (request.get_json(silent=True) or {}).get("enabled")
    if not isinstance(enabled, bool):
        return jsonify({"status": "error", "message": "Choose on or off"}), 400
    return _drive_answer(lambda m: ptz_map_service.set_patrol(m, enabled))


@ptz_map_bp.route("/birds", methods=["GET"])
@login_required
def ptz_map_birds() -> Any:
    """Where birds were seen, with the hours each spot was watched."""
    days = ptz_map_service.parse_period(request.args.get("period"))
    species = request.args.get("species") or None
    try:
        result = ptz_map_service.bird_map(
            _ptz_map(), days, species, view_helpers.get_common_name
        )
        return jsonify({"status": "success", **result})
    except Exception as exc:
        return _error_response("Bird statistics failed", exc)


@ptz_map_bp.route("/areas", methods=["GET"])
@login_required
def ptz_map_areas() -> Any:
    """False-alarm areas: suggestions and those already decided."""
    try:
        return jsonify(
            {"status": "success", **ptz_map_service.false_alarm_areas(_ptz_map())}
        )
    except Exception as exc:
        return _error_response("False-alarm areas could not be read", exc)


@ptz_map_bp.route("/areas/suggestions/<int:key>", methods=["POST"])
@login_required
def ptz_map_decide_area(key: int) -> Any:
    return _area_answer("accept", lambda m, on: ptz_map_service.decide_area(m, key, on))


@ptz_map_bp.route("/areas/<int:region_id>", methods=["POST"])
@login_required
def ptz_map_switch_area(region_id: int) -> Any:
    return _area_answer(
        "on", lambda m, on: ptz_map_service.switch_area(m, region_id, on)
    )


def _area_answer(field: str, action: Callable[[Any, bool], str | None]) -> Any:
    value = (request.get_json(silent=True) or {}).get(field)
    if not isinstance(value, bool):
        return jsonify({"status": "error", "message": "Choose yes or no"}), 400
    try:
        problem = action(_ptz_map(), value)
    except Exception as exc:
        return _error_response("False-alarm area could not be changed", exc)
    if problem:
        return jsonify({"status": "error", "message": problem}), 409
    return ptz_map_areas()


def _bad_place() -> Any:
    message = "Check the name, the times and the area of the place."
    return jsonify({"status": "error", "message": message}), 400


def _drive_answer(action: Callable[[Any], str | None]) -> Any:
    ptz_map = _ptz_map()
    try:
        problem = action(ptz_map)
        if problem:
            return jsonify({"status": "error", "message": problem}), 409
        return jsonify({"status": "success", **ptz_map_service.status(ptz_map)})
    except Exception as exc:
        return _error_response("Camera map drive failed", exc)


@ptz_map_bp.route("/setups", methods=["GET"])
@login_required
def ptz_map_setups() -> Any:
    try:
        return jsonify(
            {"status": "success", **ptz_map_service.setup_overview(_ptz_map())}
        )
    except Exception as exc:
        return _error_response("Camera maps could not be listed", exc)


@ptz_map_bp.route("/setups/use", methods=["POST"])
@login_required
def ptz_map_use_setup() -> Any:
    data = request.get_json(silent=True) or {}
    name, camera_id = data.get("name"), data.get("camera_id")
    if not isinstance(name, str) or type(camera_id) is not int:
        return jsonify({"status": "error", "message": "Choose a camera map"}), 400
    try:
        problem = ptz_map_service.use_setup(_ptz_map(), camera_id, name)
    except Exception as exc:
        return _error_response("The camera map could not be taken over", exc)
    if problem:
        return jsonify({"status": "error", "message": problem}), 409
    return jsonify({"status": "success"})


@ptz_map_bp.route("/test-bird", methods=["GET", "POST", "DELETE"])
@login_required
def ptz_map_test_bird() -> Any:
    """For developers: a simulated bird for the camera, if the environment allows it."""
    bird = ptz_test_bird_service.allowed(getattr(ptz_map_bp, "test_bird", None))
    if bird is None:
        return jsonify({"status": "error", "message": "Not available"}), 404
    if request.method == "POST":
        problem = ptz_test_bird_service.start(bird, request.get_json(silent=True))
        if problem:
            return jsonify({"status": "error", "message": problem}), 400
    elif request.method == "DELETE":
        bird.stop()
    return jsonify({"status": "success", **bird.report()})
