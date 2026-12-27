"""Live-stream blueprint — pushes UI events (detections, status) via SSE.

Routes:
- GET /api/v1/stream/detections/sse — Server-Sent Events stream consumed
  by the LED-ticker on /stream.

The actual event production happens in detection_manager via
utils.live_event_bus.get_bus().publish(...). This blueprint is a pure
read endpoint.
"""

from __future__ import annotations

import json

from flask import Blueprint, Response, current_app, request, stream_with_context

from logging_config import get_logger
from utils.live_event_bus import get_bus
from web.services.live_connection_service import LiveConnections

logger = get_logger(__name__)

live_stream_bp = Blueprint("live_stream", __name__, url_prefix="/api/v1/stream")


@live_stream_bp.get("/detections/sse")
def detections_sse() -> Response | tuple[str, int, dict[str, str]]:
    connections: LiveConnections = current_app.extensions["live_connections"]
    if not connections.try_open():
        return (
            "Too many live pages are open.\n",
            503,
            {"Content-Type": "text/plain; charset=utf-8", "Retry-After": "60"},
        )
    bus = get_bus()
    sub_id, q = bus.subscribe()
    # Set by Waitress when request lookahead is on (see main.py).
    is_closed = request.environ.get("waitress.client_disconnected")

    @stream_with_context
    def generate():
        # Initial event so the client knows it's connected and can
        # exit any "no signal" idle state immediately.
        yield f"event: hello\ndata: {json.dumps({'sub_id': sub_id})}\n\n"
        for event in bus.stream(q, is_closed=is_closed):
            if event is None:
                # SSE comment — invisible to EventSource but keeps the
                # TCP/HTTP pipe alive through reverse-proxies.
                yield ": ping\n\n"
                continue
            payload = json.dumps(event, default=str)
            yield f"event: {event.get('type', 'message')}\ndata: {payload}\n\n"

    def release() -> None:
        bus.unsubscribe(sub_id)
        connections.close()

    response = Response(generate(), mimetype="text/event-stream")
    # Not a ``finally`` in the generator: that never runs when the client
    # leaves before the first byte, and the place would be lost.
    response.call_on_close(release)
    # Tell nginx and friends NOT to buffer this — SSE depends on
    # immediate flushing per event. ("Connection" is a hop-by-hop
    # header forbidden in WSGI applications per PEP 3333; the server
    # sets it for us.)
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response
