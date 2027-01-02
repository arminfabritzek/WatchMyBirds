"""False-alarm areas of the map in use: suggest, remember the decision, look up.

Lookups happen for every detection and touch memory only. The database is read
when the owner has answered something, at most once per watcher round.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from typing import Any

from core.ptz_map_geometry import MapView, box_directions, box_sizes
from core.ptz_map_regions import (
    Answer,
    Region,
    Suggestion,
    answers_of,
    birds_since,
    is_stale,
    oldest_day,
    recent,
    suggest,
)
from utils.db import ptz_regions as store

logger = logging.getLogger(__name__)


class AreaRefused(ValueError):
    """``code`` maps to a text on the page."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class FalseAlarmAreas:
    def __init__(
        self,
        *,
        map_id: str,
        view: MapView,
        connect: Callable[[], AbstractContextManager[Any]],
        wall: Callable[[], float],
    ) -> None:
        self._map_id = map_id
        self._view = view
        self._connect = connect
        self._wall = wall
        self._lock = threading.Lock()
        self._active: tuple[Region, ...] = ()
        self._last_answer: int | None = None
        self._counts = {"suggested": 0, "paused": 0}

    # ------------------------------------------------------------ looking up
    @property
    def any_active(self) -> bool:
        return bool(self._active)

    def covers(
        self,
        pose: tuple[float, float, float],
        box: tuple[float, float, float, float],
    ) -> bool:
        """Whether a box of a frame taken at ``pose`` lies in an active area."""
        [direction] = box_directions(self._view, [pose], [box])
        [size] = box_sizes(self._view, [pose], [box])
        return size > 0 and any(r.contains(direction, size) for r in self._active)

    @property
    def counts(self) -> dict[str, int]:
        """What waits for the owner, for the closed card."""
        return dict(self._counts)

    # -------------------------------------------------------------- updating
    def sync(self) -> None:
        """Take new answers into account; cheap when there are none."""
        with self._lock, self._connect() as conn:
            newest = store.last_answer_id(conn)
            if newest != self._last_answer:
                self._refresh(conn)
                self._last_answer = newest

    def _refresh(
        self, conn: Any
    ) -> tuple[list[dict[str, Any]], list[Answer], list[Suggestion]]:
        answers = answers_of(
            self._view, store.fetch_presence_answers(conn, self._map_id)
        )
        rows = store.fetch_regions(conn, self._map_id)
        for row in rows:
            if row["state"] == "active" and birds_since(
                _region(row), row["changed_at"], answers
            ):
                row.update(state="paused", changed_at=self._now().isoformat())
                store.set_region_state(
                    conn, self._map_id, row["region_id"], "paused", row["changed_at"]
                )
                logger.info("False-alarm area paused: a bird was confirmed there")
        birds = store.fetch_unanswered_birds(
            conn, self._map_id, oldest_day(self._now())
        )
        suggestions = suggest(
            recent(answers, self._now()) + answers_of(self._view, birds),
            [_region(row) for row in rows],
        )
        self._active = tuple(_region(r) for r in rows if r["state"] == "active")
        self._counts = {
            "suggested": len(suggestions),
            "paused": sum(row["state"] == "paused" for row in rows),
        }
        return rows, answers, suggestions

    # ------------------------------------------------------------ the owner
    def overview(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows, answers, suggestions = self._refresh(conn)
            hits = store.fetch_region_hits(conn, self._map_id)
            pictures = store.fetch_thumbnails(
                conn,
                [s.detection_id for s in suggestions]
                + [
                    r["example_detection_id"] for r in rows if r["example_detection_id"]
                ],
            )
        sent = self._places(hits)
        now = self._now()
        return {
            "suggestions": [
                {
                    "key": s.detection_id,
                    "no_bird": s.no_bird,
                    "birds": s.birds,
                    "days": s.days,
                    "unanswered": s.unanswered,
                    "thumbnail": pictures.get(s.detection_id),
                    **self._circle(s.region),
                }
                for s in suggestions
            ],
            "areas": [
                {
                    "id": row["region_id"],
                    "state": row["state"],
                    "changed_at": row["changed_at"],
                    "hits": sum(_region(row).contains(*place) for place in sent),
                    "stale": row["state"] == "active"
                    and is_stale(_region(row), row["changed_at"], answers, now),
                    "thumbnail": pictures.get(row["example_detection_id"]),
                    **self._circle(_region(row)),
                }
                for row in rows
            ],
        }

    def decide(self, key: int, accept: bool) -> None:
        """Answer a suggestion; ``key`` is its example detection.

        It is worked out again here, so the page cannot invent an area.
        """
        with self._lock, self._connect() as conn:
            _, _, suggestions = self._refresh(conn)
            chosen = next((s for s in suggestions if s.detection_id == key), None)
            if chosen is None:
                raise AreaRefused("suggestion_gone")
            store.add_region(
                conn,
                {
                    "map_id": self._map_id,
                    "pan": chosen.region.pan,
                    "tilt": chosen.region.tilt,
                    "size_deg": chosen.region.size_deg,
                    "radius_deg": chosen.region.radius_deg,
                    "state": "active" if accept else "off",
                    "changed_at": self._now().isoformat(),
                    "no_bird_answers": chosen.no_bird,
                    "bird_answers": chosen.birds,
                    "example_detection_id": chosen.detection_id,
                },
            )
            self._refresh(conn)

    def switch(self, region_id: int, on: bool) -> None:
        with self._lock, self._connect() as conn:
            if not store.set_region_state(
                conn,
                self._map_id,
                region_id,
                "active" if on else "off",
                self._now().isoformat(),
            ):
                raise AreaRefused("area_gone")
            self._refresh(conn)

    def _places(
        self, rows: list[dict[str, Any]]
    ) -> list[tuple[tuple[float, float], float]]:
        rows = [row for row in rows if row["bbox_w"] and row["bbox_h"]]
        poses = [(r["ptz_pan"], r["ptz_tilt"], r["ptz_zoom"] or 1.0) for r in rows]
        boxes = [(r["bbox_x"], r["bbox_y"], r["bbox_w"], r["bbox_h"]) for r in rows]
        return list(
            zip(
                box_directions(self._view, poses, boxes),
                box_sizes(self._view, poses, boxes),
                strict=True,
            )
        )

    def _circle(self, region: Region) -> dict[str, Any]:
        """Middle and radius on the map picture, as fractions of its size."""
        x, y = self._view.to_fraction(region.pan, region.tilt)
        edge, _ = self._view.to_fraction(region.pan + region.radius_deg, region.tilt)
        _, top = self._view.to_fraction(region.pan, region.tilt + region.radius_deg)
        return {"x": x, "y": y, "radius_x": abs(edge - x), "radius_y": abs(y - top)}

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._wall(), UTC)


def _region(row: dict[str, Any]) -> Region:
    return Region(row["pan"], row["tilt"], row["size_deg"], row["radius_deg"])
