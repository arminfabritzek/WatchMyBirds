"""A simulated PTZ camera on the network: ONVIF and snapshots, with a login.

WatchMyBirds and the package's own setup command reach it like a real camera, so
nothing in either program is replaced. ``speed`` runs its time faster than ours;
the other side must then run at the same speed (``ptz_setup_fast_child``).

    python -m tests.ptz_onvif_camera --port 8899
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np

USER = "bird-owner"
PASSWORD = "S3cret&Nest-box"  # noqa: S105 - the simulated camera's own login
REALM = "simulated"

_ENVELOPE = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"'
    ' xmlns:tt="http://www.onvif.org/ver10/schema"'
    ' xmlns:tds="http://www.onvif.org/ver10/device/wsdl"'
    ' xmlns:trt="http://www.onvif.org/ver10/media/wsdl"'
    ' xmlns:tptz="http://www.onvif.org/ver20/ptz/wsdl"'
    ' xmlns:ter="http://www.onvif.org/ver10/error">'
    "<s:Body>{}</s:Body></s:Envelope>"
)


class ScaledClock:
    """Real time, ``speed`` times faster."""

    def __init__(self, speed: float = 1.0) -> None:
        self.speed = speed

    def now(self) -> float:
        return time.monotonic() * self.speed

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds / self.speed)


class OnvifCamera:
    """The camera's behaviour can be changed while it runs (public attributes)."""

    def __init__(
        self, params: Any, *, world: Any = None, speed: float = 1.0, port: int = 0
    ) -> None:
        from image_guided_ptz.drivers.simulated import SimCamera

        self.clock = ScaledClock(speed)
        self.sim = SimCamera(params, self.clock, world)
        self._lock = threading.RLock()
        self.offline = False
        self.dark = False
        self.snapshots = True
        self.declares_move = True
        self.axes = {"pan": 1.0, "tilt": 1.0, "zoom": 1.0}  # 0: missing, -1: reversed
        self.moves: list[tuple[float, float, float]] = []
        self.stops = 0
        self.moving = False
        self.rejected_logins = 0
        camera = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802 - name given by the base class
                camera._get(self)

            def do_POST(self) -> None:  # noqa: N802
                camera._post(self)

        class Server(ThreadingHTTPServer):
            request_queue_size = 64  # with 5, a busy computer refuses connections

        self.server = Server(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    # ------------------------------------------------------------ lifecycle
    def start(self) -> OnvifCamera:
        self._thread.start()
        return self

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    # --------------------------------------------------------------- camera
    def picture(self) -> np.ndarray:
        """What the lens shows now (the stream, in WatchMyBirds' place)."""
        with self._lock:
            pan, tilt, zoom = self.sim.pose_at(
                self.clock.now() - self.sim.params.latency_s
            )
        image = self.sim.world.render(pan, tilt, zoom)
        return (image * 0.03).astype(np.uint8) if self.dark else image

    def pose(self) -> tuple[float, float, float]:
        with self._lock:
            self.sim.advance_to(self.clock.now())
            return self.sim.true_pose()

    def _move(self, pan: float, tilt: float, zoom: float) -> None:
        with self._lock:
            self.moves.append((pan, tilt, zoom))
            now = self.clock.now()
            pan, tilt, zoom = (
                value * self.axes[axis]
                for axis, value in (("pan", pan), ("tilt", tilt), ("zoom", zoom))
            )
            if self.moving:
                self.sim.stop_motion(None, now)
            self.moving = True
            speed = max(abs(pan), abs(tilt), abs(zoom))
            if speed:
                self.sim.start_motion(now, pan, tilt, zoom, speed)

    def _stop(self) -> None:
        with self._lock:
            self.sim.stop_motion(None, self.clock.now())
            self.stops += 1
            self.moving = False

    # ----------------------------------------------------------------- http
    def _drop(self, request: BaseHTTPRequestHandler) -> bool:
        if self.offline:
            request.close_connection = True
            request.connection.close()
        return self.offline

    @staticmethod
    def _send(
        request: BaseHTTPRequestHandler,
        code: int,
        body: bytes,
        kind: str,
        **headers: str,
    ) -> None:
        request.send_response(code)
        request.send_header("Content-Type", kind)
        request.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            request.send_header(name.replace("_", "-"), value)
        request.end_headers()
        request.wfile.write(body)

    def _get(self, request: BaseHTTPRequestHandler) -> None:
        if self._drop(request):
            return
        if not self._digest_ok(request):
            challenge = (
                f'Digest realm="{REALM}", nonce="{time.time_ns():x}", qop="auth"'
            )
            self._send(request, 401, b"", "text/plain", WWW_Authenticate=challenge)
            return
        if not self.snapshots:
            self._send(request, 404, b"", "text/plain")
            return
        data = cv2.imencode(".jpg", self.picture(), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        self._send(request, 200, data.tobytes(), "image/jpeg")

    @staticmethod
    def _digest_ok(request: BaseHTTPRequestHandler) -> bool:
        header = request.headers.get("Authorization", "")
        given = dict(re.findall(r'(\w+)="?([^",]+)"?', header))
        if not header.startswith("Digest") or given.get("username") != USER:
            return False

        def md5(text: str) -> str:
            return hashlib.md5(text.encode()).hexdigest()  # noqa: S324 - HTTP digest

        first = md5(f"{USER}:{REALM}:{PASSWORD}")
        second = md5(f"GET:{given['uri']}")
        wanted = md5(
            f"{first}:{given['nonce']}:{given['nc']}:{given['cnonce']}:auth:{second}"
        )
        return given.get("response") == wanted

    @staticmethod
    def _token_ok(body: str) -> bool:
        def field(name: str) -> str:
            found = re.search(rf"<(?:\w+:)?{name}(?:\s[^>]*)?>([^<]*)<", body)
            return found.group(1) if found else ""

        digest = hashlib.sha1(  # noqa: S324 - WS-UsernameToken
            base64.b64decode(field("Nonce"))
            + field("Created").encode()
            + PASSWORD.encode()
        ).digest()
        return (
            field("Username") == USER
            and field("Password") == base64.b64encode(digest).decode()
        )

    def _post(self, request: BaseHTTPRequestHandler) -> None:
        body = request.rfile.read(int(request.headers["Content-Length"])).decode()
        if self._drop(request):
            return
        operation = re.search(r"Body>\s*<(?:\w+:)?(\w+)", body)
        name = operation.group(1) if operation else ""
        if not self._token_ok(body):
            self.rejected_logins += 1
            answer, code = _fault("ter:NotAuthorized"), 400
        else:
            answer = self._answer(name, body)
            code = 500 if "Fault>" in answer else 200
        self._send(
            request,
            code,
            _ENVELOPE.format(answer).encode(),
            "application/soap+xml; charset=utf-8",
        )

    def _answer(self, name: str, body: str) -> str:
        base = f"http://127.0.0.1:{self.port}"
        if name == "GetCapabilities":
            services = "".join(
                f"<tt:{kind}><tt:XAddr>{base}/onvif/{kind.lower()}</tt:XAddr>{extra}"
                f"</tt:{kind}>"
                for kind, extra in (
                    ("Device", ""),
                    ("Media", "<tt:StreamingCapabilities/>"),
                    ("PTZ", ""),
                )
            )
            return (
                "<tds:GetCapabilitiesResponse><tds:Capabilities>"
                f"{services}</tds:Capabilities></tds:GetCapabilitiesResponse>"
            )
        if name == "GetDeviceInformation":
            fields = ("Manufacturer", "Model", "FirmwareVersion", "SerialNumber")
            inner = "".join(f"<tds:{f}>Simulated</tds:{f}>" for f in fields)
            return (
                f"<tds:GetDeviceInformationResponse>{inner}<tds:HardwareId>1"
                "</tds:HardwareId></tds:GetDeviceInformationResponse>"
            )
        if name == "GetProfiles":
            return (
                '<trt:GetProfilesResponse><trt:Profiles token="main" fixed="true">'
                "<tt:Name>main</tt:Name></trt:Profiles></trt:GetProfilesResponse>"
            )
        if name in ("GetSnapshotUri", "GetStreamUri"):
            if name == "GetSnapshotUri" and not self.snapshots:
                return _fault("ter:ActionNotSupported")
            return (
                f"<trt:{name}Response><trt:MediaUri><tt:Uri>{base}/snapshot.jpg"
                "</tt:Uri><tt:InvalidAfterConnect>false</tt:InvalidAfterConnect>"
                "<tt:InvalidAfterReboot>false</tt:InvalidAfterReboot>"
                f"<tt:Timeout>PT0S</tt:Timeout></trt:MediaUri></trt:{name}Response>"
            )
        if name == "GetServiceCapabilities":
            return (
                "<tptz:GetServiceCapabilitiesResponse><tptz:Capabilities/>"
                "</tptz:GetServiceCapabilitiesResponse>"
            )
        if name == "GetNodes":
            return self._nodes()
        if name == "GetPresets":
            return "<tptz:GetPresetsResponse/>"
        if name == "GetStatus":
            return (
                "<tptz:GetStatusResponse><tptz:PTZStatus><tt:UtcTime>"
                "2030-01-01T00:00:00Z</tt:UtcTime></tptz:PTZStatus>"
                "</tptz:GetStatusResponse>"
            )
        if name == "ContinuousMove":
            pan_tilt = re.search(r"<[^>]*PanTilt[^>]*>", body)
            zoom = re.search(r"<[^>]*Zoom[^>]*>", body)
            self._move(
                _attribute(pan_tilt, "x"),
                _attribute(pan_tilt, "y"),
                _attribute(zoom, "x"),
            )
            return "<tptz:ContinuousMoveResponse/>"
        if name == "Stop":
            self._stop()
            return "<tptz:StopResponse/>"
        return _fault("ter:ActionNotSupported")

    def _nodes(self) -> str:
        def space(tag: str, *ranges: str) -> str:
            inner = "".join(
                f"<tt:{r}><tt:Min>-1</tt:Min><tt:Max>1</tt:Max></tt:{r}>"
                for r in ranges
            )
            return f"<tt:{tag}><tt:URI>urn:sim</tt:URI>{inner}</tt:{tag}>"

        spaces = ""
        if self.declares_move:
            spaces = space("ContinuousPanTiltVelocitySpace", "XRange", "YRange")
            if self.axes["zoom"]:
                spaces += space("ContinuousZoomVelocitySpace", "XRange")
        return (
            '<tptz:GetNodesResponse><tptz:PTZNode token="node"><tt:Name>node</tt:Name>'
            f"<tt:SupportedPTZSpaces>{spaces}</tt:SupportedPTZSpaces>"
            "<tt:MaximumNumberOfPresets>0</tt:MaximumNumberOfPresets>"
            "<tt:HomeSupported>false</tt:HomeSupported></tptz:PTZNode>"
            "</tptz:GetNodesResponse>"
        )


def _attribute(tag: re.Match[str] | None, name: str) -> float:
    found = re.search(rf'\b{name}="([^"]+)"', tag.group(0)) if tag else None
    return float(found.group(1)) if found else 0.0


def _fault(subcode: str) -> str:
    return (
        "<s:Fault><s:Code><s:Value>s:Receiver</s:Value><s:Subcode>"
        f"<s:Value>{subcode}</s:Value></s:Subcode></s:Code><s:Reason>"
        '<s:Text xml:lang="en">not possible</s:Text></s:Reason></s:Fault>'
    )


def garden_params(seed: int = 3, **overrides: Any) -> Any:
    """Like the common cheap camera; it rests at its upper stop."""
    from image_guided_ptz.drivers.simulated import real_like_params

    settings = {
        "tilt_limits": (-45.0, 0.0),
        "pan_limits": (-80.0, 80.0),
        "start_tilt": 0.0,
        **overrides,
    }
    return real_like_params(seed=seed, **settings)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    camera = OnvifCamera(garden_params(), speed=args.speed, port=args.port)
    print(f"camera on port {camera.port}", flush=True)
    camera.server.serve_forever()


if __name__ == "__main__":
    main()
