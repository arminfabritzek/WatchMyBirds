"""Turns bird visits into checked video clips.

The detection loop reports what it sees and lends its idle time. Everything
slow happens on a worker thread that exists only while clips are switched on.

A clip is published only after every sampled picture of it was checked and none
showed a person. Every other outcome deletes it: a person, a failed or missing
check, no saved photo, a broken file, a pause or a restart.
"""

from __future__ import annotations

import hashlib
import queue
import shutil
import tempfile
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from camera.clip_recorder import (
    MAX_KEYFRAME_INTERVAL,
    ClipFrames,
    ClipInfo,
    ClipRecorder,
    ClipVideoError,
    write_clip,
)
from config import go2rtc_relay_url, photo_rule_number
from core import visit_clips
from core.technical_storage import free_space_from_visit_pictures
from detectors.interfaces.detection import DetectionResult
from detectors.services.detection_service import DetectionService
from logging_config import get_logger
from utils.db import closing_connection
from utils.path_manager import PathManager

logger = get_logger(__name__)

# The clip shows the arrival: how the bird comes in and what it does first.
LEAD_SECONDS = 5.0
FOLLOW_SECONDS = 10.0
# A bird that hops out of view for a moment is still the same visit.
VISIT_GAP_SECONDS = 30.0
# Otherwise a busy feeder would get a single clip per day.
NEW_CLIP_AFTER_SECONDS = 300.0
# Someone walking through the picture is visible for longer than half a second.
CHECK_FRAMES_PER_SECOND = 2.0
# Stations without idle time check only when no bird needs the detector.
QUIET_SECONDS = 60.0
# About 17 clips at 4 Mbit/s; system temp can be a small memory disk.
MAX_WAITING_BYTES = 150 * 1024 * 1024
MAX_WAITING_SECONDS = 3600.0
# Classifying and saving a photo can lag behind the detection.
PHOTO_GRACE_SECONDS = 60.0
# Longer than from a clip's first picture until it is cut, at the latest.
PERSON_MEMORY_SECONDS = 2 * MAX_KEYFRAME_INTERVAL + 60.0
TICK_SECONDS = 0.25
SPACE_CHECK_SECONDS = 5.0


@dataclass(eq=False)
class _Clip:
    first_bird: float
    first_bird_at: float
    visit_end: float | None = None
    photos: set[str] = field(default_factory=set)
    linked: set[str] = field(default_factory=set)
    video: Path | None = None
    info: ClipInfo | None = None
    size: int = 0
    started_at: float = 0.0
    checked: int = 0
    model_id: str = ""
    clean: bool = False
    # Why this clip must not be published.
    rejected: str = ""
    clip_id: int | None = None

    @property
    def begin(self) -> float:
        return self.first_bird - LEAD_SECONDS

    @property
    def end(self) -> float:
        return self.first_bird + FOLLOW_SECONDS


class _Check:
    """Pictures of one clip on their way to the detection thread."""

    def __init__(self, clip: _Clip) -> None:
        self.clip = clip
        self.pictures: queue.Queue[Any] = queue.Queue(maxsize=3)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._feed, name="ClipCheck", daemon=True)
        self.thread.start()

    def _feed(self) -> None:
        frames = None
        try:
            assert self.clip.video is not None and self.clip.info is not None
            frames = ClipFrames(
                self.clip.video, self.clip.info, CHECK_FRAMES_PER_SECOND
            )
            while (picture := frames.read()) is not None:
                if not self._put(picture):
                    return
            self._put("end")
        except Exception as exc:  # noqa: BLE001 - any failure means unchecked
            logger.warning("Clip could not be decoded for its check: %s", exc)
            self._put("failed")
        finally:
            if frames is not None:
                frames.close()

    def _put(self, item: Any) -> bool:
        while not self.stop.is_set():
            try:
                self.pictures.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False


class ClipCoordinator:
    """Public methods never raise and never wait for clip work."""

    def __init__(
        self,
        config: dict[str, Any],
        detection_service: DetectionService,
        paths: PathManager,
        *,
        source_id: Callable[[], int | None],
        is_paused: Callable[[], bool],
    ) -> None:
        self._config = config
        self._detection = detection_service
        self._paths = paths
        self._source_id = source_id
        self._is_paused = is_paused
        self._lock = threading.RLock()
        self._clips: list[_Clip] = []
        self._current: _Clip | None = None
        self._last_bird = float("-inf")
        self._last_person = float("-inf")
        self._persons: deque[float] = deque()
        self._check: _Check | None = None
        self._inference_seconds = 0.0
        self._skipped_cycle = False
        self._discards: Counter[str] = Counter()
        self._discard_day = date.today()
        self._recorder: ClipRecorder | None = None
        self._staging: Path | None = None
        self._space_checked = float("-inf")
        self._space_ok = True
        self._problem = ""
        self._worker: threading.Thread | None = None
        self._worker_stop = threading.Event()

    # -- detection thread ---------------------------------------------------

    def sync(self) -> None:
        """Follow the switch. Called once per detection cycle."""
        enabled = self._config.get("VISIT_CLIPS_ENABLED") is True
        if self._worker is None and not enabled:
            return
        try:
            if not enabled:
                self._worker_stop.set()
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = None
            if enabled:
                self._worker_stop = threading.Event()
                self._worker = threading.Thread(
                    target=self._run,
                    args=(self._worker_stop,),
                    name="VisitClips",
                    daemon=True,
                )
                self._worker.start()
        except Exception:
            logger.exception("Visit clips could not follow the switch")

    def observe(
        self,
        result: DetectionResult,
        *,
        bird: bool,
        received_monotonic: float,
        received_at: float,
    ) -> None:
        """Report one live frame. ``bird`` means strong enough to be saved."""
        if self._worker is None:
            return
        try:
            with self._lock:
                self._note_inference(result.inference_time_ms / 1000)
                if result.person_detected:
                    self._person_seen(received_monotonic)
                elif bird:
                    self._bird_seen(received_monotonic, received_at)
        except Exception:
            logger.exception("Visit clips could not follow a frame")

    def _person_seen(self, moment: float) -> None:
        self._last_person = moment
        self._persons.append(moment)
        while self._persons[0] < moment - PERSON_MEMORY_SECONDS:
            self._persons.popleft()
        for clip in self._clips:
            if clip.begin <= moment <= clip.end and clip.clip_id is None:
                self._reject(clip, "person")
        self._hold_ring()

    def _bird_seen(self, moment: float, wall: float) -> None:
        if moment - self._last_bird >= VISIT_GAP_SECONDS:
            self._end_visit()
        self._last_bird = moment
        current = self._current
        if current is not None and moment - current.first_bird < NEW_CLIP_AFTER_SECONDS:
            return
        recorder = self._recorder
        if (
            recorder is None
            or moment - self._last_person <= LEAD_SECONDS
            or not recorder.ring.covers(moment - LEAD_SECONDS)
        ):
            return
        if current is not None:
            current.visit_end = moment
        self._current = _Clip(first_bird=moment, first_bird_at=wall)
        self._clips.append(self._current)
        self._hold_ring()

    def _end_visit(self) -> None:
        if self._current is not None:
            self._current.visit_end = self._last_bird
            self._current = None

    def photo_saved(self, filename: str, received_monotonic: float) -> None:
        """Link a stored bird photo to the clip of its visit."""
        if self._worker is None:
            return
        with self._lock:
            for clip in reversed(self._clips):
                if clip.first_bird <= received_monotonic and (
                    clip.visit_end is None or received_monotonic <= clip.visit_end
                ):
                    clip.photos.add(filename)
                    return

    def use_idle_time(self, seconds: float) -> float:
        """Check waiting clips for persons. Returns the seconds used."""
        if self._check is None:
            return 0.0
        started = time.monotonic()
        try:
            self._check_pictures(started, seconds)
        except Exception:
            logger.exception("Clip check failed")
            with self._lock:
                if self._check is not None:
                    self._reject(self._check.clip, "unchecked")
        return time.monotonic() - started

    def _check_pictures(self, started: float, seconds: float) -> None:
        needed = self._inference_seconds * 1.2
        if seconds < needed:
            # No idle time at all. Take over every second cycle, but only
            # while no bird is around that the detector could miss.
            self._skipped_cycle = not self._skipped_cycle
            if self._skipped_cycle or started - self._last_bird < QUIET_SECONDS:
                return
            self._check_one(timeout=0.0)
            return
        while True:
            spare = seconds - (time.monotonic() - started)
            needed = self._inference_seconds * 1.2
            if spare < needed or not self._check_one(timeout=spare - needed):
                return

    def _check_one(self, *, timeout: float) -> bool:
        check = self._check
        if check is None:
            return False
        try:
            picture = check.pictures.get(timeout=max(0.001, timeout))
        except queue.Empty:
            return False
        clip = check.clip
        if isinstance(picture, str):
            with self._lock:
                assert clip.info is not None
                expected = int(clip.info.duration * CHECK_FRAMES_PER_SECOND) - 1
                if picture == "end" and clip.checked >= max(1, expected):
                    clip.clean = True
                else:
                    self._reject(clip, "unchecked")
            return False
        # The same detector and the same person result as for live frames.
        result = self._detection.detect(frame=picture, save_threshold=1.0)
        with self._lock:
            self._note_inference(result.inference_time_ms / 1000)
            clip.checked += 1
            clip.model_id = clip.model_id or result.model_id
            if result.person_detected:
                self._reject(clip, "person")
            elif (
                result.person_score is None
                or not result.model_id
                or result.model_id != clip.model_id
            ):
                self._reject(clip, "unchecked")
            return not clip.rejected

    def _note_inference(self, seconds: float) -> None:
        # Follows a slow machine quickly and forgets a single hiccup.
        known = self._inference_seconds or seconds
        self._inference_seconds = known + 0.3 * (seconds - known)

    def _reject(self, clip: _Clip, reason: str) -> None:
        with self._lock:
            if clip.rejected:
                return
            clip.rejected = reason
            clip.clean = False
            today = date.today()
            if today != self._discard_day:
                self._discard_day = today
                self._discards.clear()
            self._discards[reason] += 1

    def _hold_ring(self) -> None:
        if self._recorder is not None:
            waiting = [
                clip.begin
                for clip in self._clips
                if clip.info is None and not clip.rejected
            ]
            self._recorder.ring.hold(min(waiting) if waiting else None)

    # -- any thread ---------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """What Settings shows: whether it records, and if not, why."""
        with self._lock:
            enabled = self._config.get("VISIT_CLIPS_ENABLED") is True
            problem = self._problem
            if enabled and self._worker is None:
                problem = "Starting."
            discards = self._discards if self._discard_day == date.today() else {}
            return {
                "enabled": enabled,
                "recording": enabled and not problem,
                "problem": problem if enabled else "",
                "waiting": sum(
                    clip.clip_id is None and not clip.rejected for clip in self._clips
                ),
                "discarded_today": dict(discards),
            }

    def stop(self) -> None:
        self._worker_stop.set()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=5)

    # -- worker thread ------------------------------------------------------

    def _run(self, stop: threading.Event) -> None:
        logger.info("Visit clips started.")
        try:
            self._prepare_staging()
            with closing_connection() as conn:
                visit_clips.reconcile_clips(conn, self._paths)
        except Exception:
            logger.exception("Visit clips could not tidy up at start")
        while not stop.wait(TICK_SECONDS):
            try:
                self._step(time.monotonic())
            except Exception:
                logger.exception("Visit clip work failed; waiting clips are dropped")
                self._drop_all("failed")
        self._drop_all("stopped")
        self._stop_recorder()
        if self._staging is not None:
            shutil.rmtree(self._staging, ignore_errors=True)
        logger.info("Visit clips stopped.")

    def _prepare_staging(self) -> None:
        # Named after the station's folder, so a second station on the same
        # machine keeps its files.
        station = hashlib.sha256(str(self._paths.base_dir.resolve()).encode())
        prefix = f"wmb_clips_{station.hexdigest()[:10]}_"
        for left in Path(tempfile.gettempdir()).glob(prefix + "*"):
            shutil.rmtree(left, ignore_errors=True)
        self._staging = Path(tempfile.mkdtemp(prefix=prefix))

    def _step(self, now: float) -> None:
        obstacle = self._obstacle(now)
        if obstacle:
            self._problem = obstacle
            self._drop_all("stopped")
            self._stop_recorder()
            return
        source = str(self._config.get("VIDEO_SOURCE"))
        if self._recorder is not None and self._recorder.source != source:
            self._drop_all("stopped")
            self._stop_recorder()
        if self._recorder is None:
            recorder = self._new_recorder(source)
            recorder.start()
            with self._lock:
                self._recorder = recorder
        self._recorder.check_alive()
        problem = self._recorder.problem
        self._problem = f"No recording: {problem}." if problem else ""

        with self._lock:
            if now - self._last_bird >= VISIT_GAP_SECONDS:
                self._end_visit()
            clips = list(self._clips)
        for clip in clips:
            if clip.info is None and not clip.rejected:
                self._cut(clip, now)
        self._run_checks()
        for clip in clips:
            if clip.clean and clip.clip_id is None and clip.photos:
                self._publish(clip)
            elif clip.clip_id is not None and clip.photos != clip.linked:
                self._link(clip)
        self._forget_finished(now)

    def _new_recorder(self, source: str) -> ClipRecorder:
        return ClipRecorder(source)

    def _obstacle(self, now: float) -> str:
        """Why nothing may be recorded, or an empty string."""
        if self._is_paused():
            return "Detection is paused."
        if self._config.get("VIDEO_SOURCE") != go2rtc_relay_url(self._config):
            # A second connection could make a simple camera drop the first.
            return "Clips need go2rtc. This station reads the camera directly."
        knows_persons = self._detection.knows_persons()
        if knows_persons is False:
            return "The detection model does not recognize persons."
        if knows_persons is None and self._recorder is None:
            return "Waiting for the detection model."
        if now - self._space_checked >= SPACE_CHECK_SECONDS:
            self._space_checked = now
            self._space_ok = self._make_space()
        if not self._space_ok:
            return (
                f"Clips need {self._space_target() / 1024**3:.2f} GB of free space. "
                "Photos are still saved."
            )
        return ""

    def _space_target(self) -> int:
        reserve = photo_rule_number(
            "MIN_FREE_SPACE_GB", self._config.get("MIN_FREE_SPACE_GB")
        )
        return int(reserve * 1024**3) + visit_clips.SPACE_ABOVE_PHOTO_RESERVE

    def _free_bytes(self) -> int:
        return shutil.disk_usage(self._paths.base_dir).free

    def _make_space(self) -> bool:
        target = self._space_target()
        if self._free_bytes() >= target:
            return True
        free_space_from_visit_pictures(
            self._paths, target_bytes=target, free_bytes=self._free_bytes
        )
        with closing_connection() as conn:
            visit_clips.free_space_from_clips(
                conn, self._paths, target_bytes=target, free_bytes=self._free_bytes
            )
        return self._free_bytes() >= target

    def _cut(self, clip: _Clip, now: float) -> None:
        assert self._recorder is not None and self._staging is not None
        if now < clip.end:
            return
        try:
            cut = self._recorder.ring.cut(clip.begin, clip.end)
            if cut is None:
                if now > clip.end + MAX_KEYFRAME_INTERVAL + 10:
                    self._reject(clip, "failed")
                return
            with self._lock:
                seen = any(cut.begin <= at <= clip.end for at in self._persons)
            if seen:
                # In the lead between the key frame and the wanted start.
                self._reject(clip, "person")
                return
            waiting = sum(other.size for other in self._clips if other.video)
            if waiting + len(cut.data) > MAX_WAITING_BYTES:
                self._reject(clip, "busy")
                return
            video = self._staging / f"{int(clip.first_bird * 1000)}.mp4"
            clip.video = video
            clip.info = write_clip(cut, video)
            clip.size = video.stat().st_size
            clip.started_at = clip.first_bird_at - (clip.first_bird - cut.begin)
        except (ClipVideoError, OSError) as exc:
            logger.info("Visit has no clip: %s", exc)
            self._reject(clip, "failed")
        finally:
            with self._lock:
                self._hold_ring()

    def _run_checks(self) -> None:
        check = self._check
        if check is not None:
            if not (check.clip.clean or check.clip.rejected):
                return
            check.stop.set()
            self._check = None
        with self._lock:
            for clip in self._clips:
                if clip.info is not None and not (clip.clean or clip.rejected):
                    self._check = _Check(clip)
                    return

    def _publish(self, clip: _Clip) -> None:
        assert clip.video is not None and clip.info is not None
        with self._lock:
            photos = set(clip.photos)
            # A live frame can still reject the clip until this moment.
            if clip.rejected or self._is_paused():
                return
        try:
            with closing_connection() as conn:
                clip.clip_id = visit_clips.publish_clip(
                    conn,
                    self._paths,
                    clip.video,
                    visit_clips.NewClip(
                        source_id=self._source_id(),
                        started_at=clip.started_at,
                        first_bird_at=clip.first_bird_at,
                        duration_s=clip.info.duration,
                        codec=clip.info.codec,
                        width=clip.info.width,
                        height=clip.info.height,
                        checked_frames=clip.checked,
                        detector_model_id=clip.model_id,
                    ),
                    photos,
                )
                if clip.clip_id is not None:
                    visit_clips.trim_day(
                        conn,
                        self._paths,
                        date.fromtimestamp(clip.started_at),
                        visit_clips.MAX_CLIPS_TODAY,
                    )
        except Exception as exc:  # noqa: BLE001 - photos matter more than a clip
            logger.warning("Visit clip could not be stored: %s", exc)
            self._reject(clip, "failed")
            return
        if clip.clip_id is None:
            with self._lock:
                # These photos are gone again; another one may still come.
                clip.photos -= photos
            return
        clip.linked = photos
        clip.video.unlink(missing_ok=True)
        clip.video, clip.size = None, 0

    def _link(self, clip: _Clip) -> None:
        with self._lock:
            photos = set(clip.photos)
        with closing_connection() as conn:
            visit_clips.link_photos(conn, int(clip.clip_id or 0), photos - clip.linked)
        clip.linked = photos

    def _forget_finished(self, now: float) -> None:
        with self._lock:
            for clip in list(self._clips):
                over = (
                    clip.visit_end is not None
                    and now - clip.visit_end > PHOTO_GRACE_SECONDS
                )
                if clip.clip_id is None and not clip.rejected:
                    if clip.clean and over and not clip.photos:
                        self._reject(clip, "no_photo")
                    elif now - clip.first_bird > MAX_WAITING_SECONDS:
                        self._reject(clip, "unchecked")
                if clip.rejected or (clip.clip_id is not None and over):
                    self._clips.remove(clip)
                    if clip.video is not None:
                        clip.video.unlink(missing_ok=True)

    def _drop_all(self, reason: str) -> None:
        with self._lock:
            check, self._check = self._check, None
            if check is not None:
                check.stop.set()
            for clip in self._clips:
                if clip.clip_id is None:
                    self._reject(clip, reason)
                if clip.video is not None:
                    clip.video.unlink(missing_ok=True)
            self._clips.clear()
            self._current = None

    def _stop_recorder(self) -> None:
        with self._lock:
            recorder, self._recorder = self._recorder, None
        if recorder is not None:
            recorder.stop()
