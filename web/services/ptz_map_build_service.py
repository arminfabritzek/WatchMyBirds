"""Creating the camera map: what the page says in every situation.

Written for somebody who watches birds, not cameras: what happened, whether
anything is lost, and what to do next.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.ptz_map_build import (
    START_OVER_REASONS,
    BuildRefused,
    MapBuilder,
    small_jpeg,
)
from logging_config import get_logger
from web.services import ptz_map_service

logger = get_logger(__name__)

STEPS = {
    "bringup": "Check the camera's movements",
    "calibrate": "Measure how fast it turns",
    "range": "Find out how far it turns",
    "map": "Take the pictures for the map",
    "home": "Set the wide view",
    "zoom": "Measure the zoom",
    "localization": "Test the map",
    "selfcheck": "Test drives",
    "return_home": "Back to the wide view",
}


@dataclass(frozen=True)
class Text:
    title: str
    help: str


# Found before anything was measured. At most the camera has zoomed out.
REFUSED = {
    "stopped_early": Text(
        "Stopped before anything was measured.",
        "Start again when you are ready.",
    ),
    "camera_away": Text(
        "The camera stopped answering during the first check.",
        "Check its power and Wi-Fi. Start again when the video runs.",
    ),
    "camera_removed": Text(
        "The camera was removed from the settings.",
        "Add it again in Settings → Camera, then start again.",
    ),
    "interrupted": Text(
        "The first check was interrupted.",
        "Please start again.",
    ),
    "internal": Text(
        "Something went wrong in WatchMyBirds during the first check.",
        "Please start again. If it happens again, report it with the time from the "
        "log.",
    ),
    "no_picture": Text(
        "There is no camera picture right now.",
        "Open Live and wait until the video runs, then start again.",
    ),
    "dark": Text(
        "It is too dark.",
        "The setup needs about an hour of daylight. Start it in the morning or "
        "around noon.",
    ),
    "night_view": Text(
        "The picture has no colour.",
        "The camera is probably in night mode. A map made in black and white does "
        "not work in daylight. Wait for daylight, or switch night mode off in the "
        "camera's own app. If your camera never shows colour, you can start anyway.",
    ),
    "no_answer": Text(
        "The camera does not answer.",
        "The video may still run. Check that ONVIF is switched on in the camera's "
        "own app and that address and port are right in Settings → Camera.",
    ),
    "no_login": Text(
        "User name or password of the camera is missing.",
        "The setup needs both. Enter them in Settings → Camera. Some cameras have a "
        "separate ONVIF user that you create in the camera's own app.",
    ),
    "login": Text(
        "The camera refuses the login.",
        "Check user name and password in Settings → Camera. Some cameras have a "
        "separate ONVIF user that you create in the camera's own app.",
    ),
    "not_onvif": Text(
        "Something answers at this address, but not as a camera that can be "
        "controlled.",
        "The ONVIF port is probably wrong. Look it up in the camera's own app (often "
        "80, 8000, 8080 or 2020), check that ONVIF is switched on there, and enter "
        "the port in Settings → Camera.",
    ),
    "cannot_turn": Text(
        "This camera cannot be turned over the network.",
        "The map is made for cameras that pan and tilt. A fixed camera does not "
        "need one.",
    ),
    "no_snapshot": Text(
        "The camera gives no still pictures.",
        "The setup measures with single pictures (ONVIF “snapshot”), and this "
        "camera does not offer them or they are switched off. Look for “snapshot” "
        "in the camera's own app, and install its latest firmware. Without them no "
        "map can be made with this camera.",
    ),
    "plain_view": Text(
        "The picture shows too little detail.",
        "Turn the camera to a view with trees, a house, a fence or a feeder. Sky, a "
        "lawn or a plain wall is not enough. Then start again.",
    ),
    "other_view": Text(
        "Still picture and video do not show the same view.",
        "Two causes are common: the camera was still moving, so try again; or the "
        "video is a cropped or second picture. Then choose the main stream of this "
        "camera as video source in Settings → Camera.",
    ),
    "disk_full": Text(
        "There is not enough free storage.",
        "The setup needs 500 MB for a while, the finished map about 40 MB. Free "
        "some space and start again.",
    ),
    "restarted": Text(
        "WatchMyBirds was restarted during the first check.",
        "Nothing was changed. Please start again.",
    ),
}

PAUSED = {
    "user": Text(
        "Paused.",
        "Everything measured so far is kept.",
    ),
    "disk_full": Text(
        "The storage is full.",
        "The camera stands still. Everything measured so far is kept. Free at least "
        "500 MB, then continue.",
    ),
    "interrupted": Text(
        "The setup was interrupted.",
        "Everything measured so far is kept. Continue when you are ready.",
    ),
    "stopped": Text(
        "Stopped.",
        "The camera stands still. Everything measured so far is kept, so you can "
        "continue later.",
    ),
    "dark": Text(
        "It got too dark.",
        "Everything measured so far is kept. Continue in daylight, tomorrow for "
        "example.",
    ),
    "camera_away": Text(
        "The camera did not answer for a while.",
        "Everything measured so far is kept. Check its power and Wi-Fi. Continue "
        "when the video runs again.",
    ),
    "view_changed": Text(
        "The camera no longer shows its start view.",
        "The measured parts only fit together from the same view. Turn the camera "
        "with the arrows until the live picture looks like the start picture, "
        "zoomed out, and continue.",
    ),
}

FAILED = {
    "cannot_pan_tilt": Text(
        "The camera did not turn.",
        "It accepts the commands, but the picture does not change. Make sure it is "
        "zoomed out completely, because close-ups hide small moves. Then try the arrows "
        "on Live. If they do nothing either, switch on pan and tilt (PTZ) in the "
        "camera's own app or restart the camera.",
    ),
    "cannot_pan": Text(
        "The camera does not turn left and right.",
        "The map needs a camera that turns in both directions. Zoom out completely, "
        "because close-ups can hide this, and try the arrows on Live. If left and "
        "right do nothing there either, no map can be made with this camera.",
    ),
    "cannot_tilt": Text(
        "The camera does not turn up and down.",
        "The map needs a camera that turns in both directions. Zoom out completely, "
        "because close-ups can hide this, and try the arrows on Live. If up and down "
        "do nothing there either, no map can be made with this camera.",
    ),
    "directions": Text(
        "The camera's directions are not clear.",
        "It did not always turn the way it was told. Wind or something moving close "
        "to the lens can cause this. Start over when it is calm.",
    ),
    "home_unusable": Text(
        "The view at the start may be hard to find again.",
        "Everything measured is kept. You can use this view all the same, or turn "
        "the camera with the arrows to a view with more detail, zoomed out. "
        "Then choose “Use this view”.",
    ),
    "selfcheck": Text(
        "The map is ready, but some test drives missed their target.",
        "Often it was wind, or somebody walking through the picture. “Try again” "
        "repeats only the test drives, about 7 minutes.",
    ),
    "map_unreliable": Text(
        "The map is not reliable enough.",
        "The camera did not find itself again in its own pictures. This happens in "
        "strong wind, in changing light, or where many views show little detail. "
        "Start over on a calm day.",
    ),
    "step": Text(
        "This step did not work: {step}.",
        "It was already tried twice. Wind, rain, or something moving close to the "
        "lens can be the cause. “Try again” repeats only this step. If it fails "
        "again, start over from a view with more detail.",
    ),
    "interrupted": Text(
        "The setup ended unexpectedly.",
        "Everything measured so far is kept. Try again.",
    ),
    "camera_removed": Text(
        "The camera was removed from the settings.",
        "Discard this setup, or add the camera again and start over.",
    ),
    "map_changed": Text(
        "Another map was put in use while the zoom was measured.",
        "The measured zoom belongs to the old map and was not used. Nothing in the "
        "map in use was changed. Start over to measure the zoom of the map in use.",
    ),
    "map_unreadable": Text(
        "The new map could not be opened.",
        "Everything measured is kept. Try again. If it happens again, start over.",
    ),
    "too_long": Text(
        "The setup took far too long and was ended.",
        "The camera probably answers very slowly. Check its Wi-Fi, then try again.",
    ),
    "package_missing": Text(
        "The part of WatchMyBirds that makes the map is not installed here.",
        "Update WatchMyBirds, then try again.",
    ),
    "internal": Text(
        "Something went wrong in WatchMyBirds.",
        "Everything measured so far is kept. Try again. If it happens again, please "
        "report it with the time from the log.",
    ),
}
FREE_TO_USE = "You can use the camera meanwhile; it finds the way back itself."
TURN_BACK = (
    "The camera cannot find its way back alone yet: if you move it meanwhile, turn it "
    "back to the start picture before you continue. The patrol waits until then."
)
NOT_FOLLOWED = (
    "“Follow with the camera map” is on: birds are not followed until you finish or "
    "discard this setup."
)
KEEPS_OLD_MAP = "Your current map stays in use."

REQUESTS = {
    "running": "The setup is already running.",
    "package_missing": FAILED["package_missing"].title,
    "no_camera": "There is no camera that can be turned. Add it in Settings → Camera.",
    "no_map": "The zoom of this map cannot be measured again. Create a new map.",
    "unfinished": "An unfinished setup is waiting. Continue it, or start over here.",
    "camera_away": "The camera does not confirm a stop. Check its power and Wi-Fi, "
    "then try again.",
    "disk_full": "There is not enough free storage. Free 500 MB and try again.",
    "busy": "The camera is in use by another task. Try again when it is finished.",
    "nothing": "That is not possible any more. This is the current state.",
}


def builder(detection_manager: Any) -> MapBuilder | None:
    ptz_map = ptz_map_service.of(detection_manager)
    return None if ptz_map is None else ptz_map.builder


def page(detection_manager: Any) -> dict[str, Any]:
    """All the page and its self-updating part need."""
    ptz_map = ptz_map_service.of(detection_manager)
    if ptz_map is None:
        return {"available": False, "camera_id": None, "job": None, "map": None}
    result = ptz_map.builder.status()
    result["no_camera"] = result["camera_id"] is None
    live = ptz_map.status()
    result["map"] = {"places": len(live["places"])} if live["available"] else None
    zoom = ptz_map.builder.zoom_of_map()
    # Also after a zoom measurement that was refused or discarded.
    result["zoom_text"] = _zoom_text(zoom) if zoom and zoom["has_zoom"] else ""
    if result["job"] is not None:
        _describe(result["job"], has_map=live["available"])
        follow = ptz_map.follow
        if (
            result["job"]["state"] in ("paused", "failed")
            and follow.allowed()
            and follow.setup_waits()
        ):
            result["job"]["help"] += " " + NOT_FOLLOWED
    return result


def _describe(job: dict[str, Any], *, has_map: bool) -> None:
    for step in job["steps"]:
        step["text"] = STEPS[step["step"]]
    current = next((s for s in job["steps"] if s["status"] != "done"), None)
    job["step_number"] = job["steps"].index(current) + 1 if current else None
    job["current"] = current["text"] if current else ""
    job["left_text"] = _duration(job["seconds_left"])
    text = {"refused": REFUSED, "paused": PAUSED, "failed": FAILED}.get(
        job["state"], {}
    ).get(job["reason"])
    if text is None and job["state"] == "failed":
        text = FAILED["internal"]
    if text is not None:
        failed_step = STEPS.get(job["step"], "").lower()
        job["title"] = text.title.format(step=failed_step)
        job["help"] = text.help
        if has_map and job["state"] == "failed":
            job["help"] += " " + KEEPS_OLD_MAP
        if job["state"] == "paused" and job["reason"] in ("user", "stopped"):
            job["help"] += " " + (FREE_TO_USE if job["finds_back"] else TURN_BACK)
    job["actions"] = _actions(job)
    if job["state"] == "done":
        result = job["result"]
        job["zoom_text"] = _zoom_text(
            {
                "complete": result.get("zoom_complete"),
                "up_to": result.get("zoom_up_to"),
                "has_zoom": job["has_zoom"],
            }
        )


def _actions(job: dict[str, Any]) -> list[str]:
    state, reason = job["state"], job["reason"]
    if state == "paused":
        return ["continue", "start_over", "discard"]
    if state != "failed":
        return []
    if reason == "home_unusable":
        return ["use_view", "start_over", "discard"]
    if reason in START_OVER_REASONS:
        return ["start_over", "discard"]
    return ["try_again", "start_over", "discard"]


def _zoom_text(zoom: dict[str, Any]) -> str:
    if zoom["complete"]:
        return ""
    if not zoom["has_zoom"]:
        return (
            "Your camera did not zoom during the check. The map does not need it; "
            "only close-up places are not available."
        )
    reach = float(zoom["up_to"] or 1.0)
    limit = (
        f"Close-up places work up to {reach:.1f}× zoom."
        if reach > 1.05
        else ("Close-up places are not available yet.")
    )
    return (
        "The zoom could not be measured completely, usually because of wind. The map "
        f"works. {limit} You can measure only the zoom again on a calm day, about "
        "15 minutes."
    )


def _duration(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    if minutes >= 10:
        minutes = round(minutes / 5) * 5
    if minutes < 60:
        return f"about {minutes} minute{'' if minutes == 1 else 's'}"
    hours, rest = divmod(minutes, 60)
    return f"about {hours} h {rest} min" if rest else f"about {hours} h"


def act(
    detection_manager: Any,
    action: str,
    *,
    night_allowed: bool = False,
    start_over: bool = False,
) -> str | None:
    """Carry out one button of the page; returns what is wrong, or None."""
    making = builder(detection_manager)
    if making is None:
        return REQUESTS["package_missing"]
    actions: dict[str, Callable[[], None]] = {
        "start": lambda: making.start(
            night_allowed=night_allowed, start_over=start_over
        ),
        "zoom": lambda: making.start(kind="zoom", start_over=start_over),
        "continue": making.resume,
        "use_view": making.use_current_view,
        "pause": making.pause,
        "stop": making.halt,
        "discard": making.discard,
    }
    if action not in actions:
        return REQUESTS["nothing"]
    try:
        actions[action]()
    except BuildRefused as exc:
        logger.info("Camera map setup: %s refused (%s)", action, exc)
        return REQUESTS.get(exc.code, REQUESTS["nothing"])
    return None


def live_view(detection_manager: Any) -> bytes | None:
    """The newest picture as a small JPEG, to aim the camera with."""
    frame = detection_manager.get_display_frame() if detection_manager else None
    return None if frame is None else small_jpeg(frame)


def start_picture(detection_manager: Any) -> Path | None:
    making = builder(detection_manager)
    return None if making is None else making.start_picture()
