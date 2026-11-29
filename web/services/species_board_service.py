"""Best of Species from the nightly snapshot plus live stars and live checks.

A page load reads every starred photo through a small index and checks only
the stored photos of the species it draws. It never ranks the archive.
"""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from core import species_board_snapshot
from core.gallery_core import order_board_species
from logging_config import get_logger
from web.services import db_service

logger = get_logger(__name__)

UNKNOWN_SPECIES_KEY = "Unknown_species"


@dataclass(frozen=True)
class BoardInputs:
    pools: list[dict[str, Any]]
    starred: list[dict[str, Any]]
    species_keys: set[str] | None

    @property
    def preparing(self) -> bool:
        return self.species_keys is None


def _start_nightly_job() -> None:
    from web.services import nightly_job_hub

    result = nightly_job_hub.run_now("species_board", reason="snapshot missing")
    logger.info("Best of Species snapshot requested: %s", result.get("status"))


class SpeciesBoardService:
    def __init__(
        self,
        *,
        load_snapshot: Callable[[], dict | None] = species_board_snapshot.load,
        request_rebuild: Callable[[], None] = _start_nightly_job,
        retry_seconds: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._load_snapshot = load_snapshot
        self._request_rebuild = request_rebuild
        self._retry_seconds = retry_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._requested_at: float | None = None

    def snapshot(self) -> dict | None:
        snapshot = self._load_snapshot()
        if snapshot is None:
            self._rebuild_soon()
        return snapshot

    def species_keys(self) -> set[str] | None:
        snapshot = self.snapshot()
        if snapshot is None:
            return None
        return {entry["species_key"] for entry in snapshot["species"]}

    def _rebuild_soon(self) -> None:
        # The nightly run marks its day before it starts, so a failed run would
        # otherwise leave the board without a snapshot until the next night.
        with self._lock:
            now = self._clock()
            if (
                self._requested_at is not None
                and now - self._requested_at < self._retry_seconds
            ):
                return
            self._requested_at = now
        try:
            self._request_rebuild()
        except Exception:
            logger.exception("Could not request the Best of Species snapshot")

    def load_board(
        self,
        *,
        rng: random.Random,
        today_last_seen: dict[str, str] | None = None,
        limit: int = 12,
        frames_per_species: int = species_board_snapshot.FRAMES_PER_SPECIES,
    ) -> BoardInputs:
        snapshot = self.snapshot()
        entries = (
            {entry["species_key"]: entry for entry in snapshot["species"]}
            if snapshot
            else {}
        )
        today_last_seen = today_last_seen or {}
        with db_service.closing_connection() as conn:
            starred = db_service.fetch_starred_observations(conn)
            starred_keys: dict[str, list[str]] = {}
            for row in starred:
                if row["species_key"] != UNKNOWN_SPECIES_KEY:
                    starred_keys.setdefault(row["species_key"], []).append(
                        row["object_key"]
                    )
            # Stars count at once; confirmations come from the last nightly run.
            flagged = [
                {
                    "species_key": key,
                    "is_favorite_available": key in starred_keys,
                    "human_confirmed": bool(entries.get(key, {}).get("confirmed")),
                }
                for key in dict.fromkeys([*starred_keys, *entries])
                if key in starred_keys or entries[key]["confirmed"]
            ]
            order = order_board_species(flagged, rng) or [
                {"species_key": entry["species_key"]}
                for entry in sorted(entries.values(), key=lambda e: e["visit_rank"])
                if entry["frames"]
            ]
            pools: list[dict[str, Any]] = []
            # Draw a few spare species, so a species whose stored photos are all
            # gone is replaced without a second query in the usual case.
            start, batch = 0, limit + 4
            while start < len(order) and len(pools) < limit:
                chosen = order[start : start + batch]
                start, batch = start + batch, limit
                keys = {
                    item["species_key"]: self._candidate_keys(
                        item["species_key"],
                        starred_keys,
                        entries,
                        rng,
                        frames_per_species,
                    )
                    for item in chosen
                }
                rows = db_service.fetch_observations_by_keys(
                    conn, [key for species in keys.values() for key in species]
                )
                for item in chosen:
                    species = item["species_key"]
                    wanted = set(keys[species])
                    candidates = [
                        row
                        for row in rows
                        if row["species_key"] == species and row["object_key"] in wanted
                    ]
                    if not candidates:
                        continue
                    entry = entries.get(species, {})
                    pools.append(
                        {
                            "species_key": species,
                            "visit_count": int(entry.get("visit_count") or 0),
                            "last_seen_timestamp": max(
                                entry.get("last_seen_timestamp") or "",
                                today_last_seen.get(species, ""),
                            ),
                            "best_cover_score": float(
                                entry.get("best_cover_score") or 0.0
                            ),
                            "is_favorite_available": bool(
                                item.get("is_favorite_available")
                            ),
                            "human_confirmed": bool(item.get("human_confirmed")),
                            "candidates": candidates,
                        }
                    )
                    if len(pools) >= limit:
                        break
        return BoardInputs(
            pools=pools,
            starred=starred,
            species_keys=set(entries) if snapshot is not None else None,
        )

    @staticmethod
    def _candidate_keys(
        species: str,
        starred_keys: dict[str, list[str]],
        entries: dict[str, dict],
        rng: random.Random,
        limit: int,
    ) -> list[str]:
        """Live starred photos first, so a new star can lead the card at once."""
        starred = starred_keys.get(species, [])
        drawn = rng.sample(starred, min(len(starred), limit))
        stored = entries.get(species, {}).get("frames") or []
        return list(dict.fromkeys([*drawn, *stored]))[:limit]

    def starred_photos(self, rows: list[dict]) -> list[dict]:
        """Display rows for chosen starred photos, rechecking each star."""
        if not rows:
            return []
        with db_service.closing_connection() as conn:
            current = {
                row["object_key"]: row
                for row in db_service.fetch_observations_by_keys(
                    conn, [row["object_key"] for row in rows], starred=True
                )
            }
        return [
            current[row["object_key"]] for row in rows if row["object_key"] in current
        ]
