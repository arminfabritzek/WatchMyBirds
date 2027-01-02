from collections.abc import Iterator
from pathlib import Path

# Directory structure:
# data/
# ├── originals/
# │   └── YYYY-MM-DD/
# │       └── filename
# └── derivatives/
#     ├── thumbs/
#     │   └── YYYY-MM-DD/
#     │       └── filename
#     └── optimized/
#         └── YYYY-MM-DD/
#             └── filename
# └── clips/
#     └── YYYY-MM-DD/
#         └── filename


class PathManager:
    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.originals_dir = self.base_dir / "originals"
        self.derivatives_dir = self.base_dir / "derivatives"
        self.thumbs_dir = self.derivatives_dir / "thumbs"
        self.optimized_dir = self.derivatives_dir / "optimized"
        self.ptz_snapshots_dir = self.derivatives_dir / "ptz_snapshots"
        self.visual_ptz_dir = self.derivatives_dir / "visual_ptz"
        # Outside derivatives/: a clip cannot be made again from an original.
        self.clips_dir = self.base_dir / "clips"
        # Backup directory
        self.backup_dir = self.base_dir / "backup"

    def get_telemetry_metrics_path(self) -> Path:
        return self.base_dir / "telemetry_metrics.json"

    def get_ptz_snapshot_path(self, camera_id: int, kind: str = "overview") -> Path:
        """Absolute path for a PTZ overview snapshot used by the Mini-Map UI."""
        self.ptz_snapshots_dir.mkdir(parents=True, exist_ok=True)
        safe_kind = "".join(c for c in kind if c.isalnum() or c in "-_") or "overview"
        return self.ptz_snapshots_dir / f"cam{int(camera_id)}_{safe_kind}.jpg"

    def get_ptz_capabilities_path(self, camera_id: int) -> Path:
        """Absolute path for a cam's persisted capability-probe cache.

        Stores merged declared (GetServiceCapabilities + GetNodes) and
        empirical (recorded by the standalone probe tool or, later, the
        in-UI probe) capability data. The file is a hint for the
        Settings UI's tri-state pills; the source of truth is whatever
        the probe tool wrote last.
        """
        capabilities_dir = self.base_dir / "ptz_capabilities"
        capabilities_dir.mkdir(parents=True, exist_ok=True)
        return capabilities_dir / f"cam{int(camera_id)}.yaml"

    def get_visual_ptz_keyframe_path(self, camera_id: int, keyframe_id: str) -> Path:
        """Return a contained path for one visual-PTZ reference image."""
        safe_id = self._safe_visual_ptz_id(keyframe_id)
        keyframes_dir = self.visual_ptz_dir / f"cam{int(camera_id)}" / "keyframes"
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        return keyframes_dir / f"{safe_id}.jpg"

    def get_visual_ptz_debug_dir(self, camera_id: int) -> Path:
        """Return the disposable visual-alignment debug artifact directory."""
        debug_dir = self.visual_ptz_dir / f"cam{int(camera_id)}" / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        return debug_dir

    def get_ptz_map_root(self) -> Path:
        """Camera maps of ``image-guided-ptz``: one folder per camera key."""
        return self.base_dir / "ptz_map"

    def get_ptz_map_camera_dir(self, camera_key: str) -> Path:
        if len(camera_key) != 16 or any(
            c not in "0123456789abcdef" for c in camera_key
        ):
            raise ValueError("Invalid camera map key")
        return self.get_ptz_map_root() / camera_key

    def get_ptz_map_setup_dir(self, camera_key: str) -> Path:
        """The package's own setup folder (map, calibration, home view, places)."""
        return self.get_ptz_map_camera_dir(camera_key) / "setup"

    def get_ptz_map_build_dir(self, camera_key: str) -> Path:
        """A map in the making; the one in use stays untouched beside it."""
        return self.get_ptz_map_camera_dir(camera_key) / "building"

    def get_ptz_map_inbox_dir(self) -> Path:
        """Where the owner drops a finished setup folder to be taken over."""
        return self.get_ptz_map_root() / "inbox"

    def get_ptz_map_work_dir(self) -> Path:
        """Session logs and reports the package writes; disposable."""
        return self.get_ptz_map_root() / "work"

    @staticmethod
    def _safe_visual_ptz_id(value: str) -> str:
        safe = "".join(c for c in str(value) if c.isalnum() or c in "-_")
        if not safe:
            raise ValueError("keyframe_id must contain a letter or digit")
        return safe[:80]

    # -------------------------------------------------------------------------
    # Backup Path Methods
    # -------------------------------------------------------------------------
    def get_backup_dir(self) -> Path:
        """Returns the backup directory, creates if needed."""
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        return self.backup_dir

    def get_backup_tmp_db_path(self) -> Path:
        """
        Returns a unique temp DB path for backup operations.
        Format: backup/tmp_db_YYYYMMDD_HHMMSS.db
        """
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.get_backup_dir() / f"tmp_db_{timestamp}.db"

    # -------------------------------------------------------------------------
    # Restore Path Methods
    # -------------------------------------------------------------------------
    def get_restore_tmp_dir(self) -> Path:
        """Returns restore temp directory, creates if needed."""
        restore_tmp = self.base_dir / "restore_tmp"
        restore_tmp.mkdir(parents=True, exist_ok=True)
        return restore_tmp

    def get_restore_upload_path(self, filename: str) -> Path:
        """Returns path for uploaded restore archive."""
        return self.get_restore_tmp_dir() / filename

    def get_backup_before_restore_dir(self) -> Path:
        """
        Returns directory for pre-restore backups (rollback safety).
        Creates if needed.
        """
        backup_before = self.base_dir / "backup_before_restore"
        backup_before.mkdir(parents=True, exist_ok=True)
        return backup_before

    def get_restart_required_marker(self) -> Path:
        """
        Returns path to the restart-required marker file.
        This file is created when a restore operation requires a restart.
        """
        return self.base_dir / ".restart_required"

    def get_storage_usage_path(self) -> Path:
        """Return the bounded local storage-accounting history."""
        return self.base_dir / "storage_usage.json"

    def get_species_board_snapshot_path(self) -> Path:
        """Return the nightly Best of Species photo-key snapshot."""
        return self.base_dir / "species_board.json"

    def get_database_path(self) -> Path:
        return self.base_dir / "images.db"

    def get_report_tmp_dir(self) -> Path:
        return self.base_dir / "report_tmp"

    def get_training_export_dir(self, job_id: str = "") -> Path:
        if job_id and (
            len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id)
        ):
            raise ValueError("Invalid export job identity")
        root = self.base_dir / "training_exports"
        return root / job_id if job_id else root

    def disposable_files(self) -> Iterator[tuple[Path, str]]:
        for directory in (self.base_dir / "restore_tmp", self.get_report_tmp_dir()):
            yield from (
                (path, "temporary") for path in directory.rglob("*") if path.is_file()
            )
        for pattern in (
            "backup/tmp_db_*.db*",
            "*.tmp",
            ".storage-usage-*",
            "nightly_jobs/tmp*",
        ):
            yield from ((path, "temporary") for path in self.base_dir.glob(pattern))
        for pattern in (
            "logs/*",
            "vital_signs_legacy_*.csv",
            "derivatives/visual_ptz/cam*/debug/*",
        ):
            yield from (
                (path, "log")
                for path in self.base_dir.glob(pattern)
                if path.is_file() and path.name not in {"app.log", "aesthetic_tag.log"}
            )
        # Written on every drive and visit; the setup a new map replaced still
        # holds its own. Folders waiting in the inbox are the user's and stay.
        yield from ((path, "camera_map") for path in self.visit_pictures())
        for pattern in (
            "patrol_runs/*.json",
            "places/log/*.json",
            "stage_reports/*/*",
        ):
            yield from ((path, "camera_map") for path in self._setup_files(pattern))
        yield from (
            (path, "camera_map")
            for path in self.get_ptz_map_root().glob("work/data/sessions/*/*")
            if path.is_file()
        )

    def visit_pictures(self) -> Iterator[Path]:
        """Pictures the camera map took at its places, also those of a replaced map."""
        return self._setup_files("visits/*/*.jpg")

    def _setup_files(self, pattern: str) -> Iterator[Path]:
        inbox = self.get_ptz_map_inbox_dir()
        return (
            path
            for setup in ("setup", "setup_replaced_*")
            for path in self.get_ptz_map_root().glob(f"*/{setup}/{pattern}")
            if path.is_file() and inbox not in path.parents
        )

    def get_nightly_job_status_path(self, name: str) -> Path:
        """Return the lifecycle status path for one registered job."""
        if not name or any(
            c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name
        ):
            raise ValueError("Invalid nightly job name")
        return self.base_dir / "nightly_jobs" / f"{name}.json"

    def get_date_folder(self, date_str: str) -> str:
        """Returns the YYYY-MM-DD folder name from various inputs."""
        # Assume input is either YYYY-MM-DD or YYYYMMDD prefix
        if "-" not in date_str and len(date_str) >= 8:
            # Convert YYYYMMDD... to YYYY-MM-DD
            return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
        return date_str

    def ensure_date_structure(self, date_str: str):
        """Creates the necessary folder structure for a given date."""
        date_folder = self.get_date_folder(date_str)
        for folder in [self.originals_dir, self.thumbs_dir, self.optimized_dir]:
            (folder / date_folder).mkdir(parents=True, exist_ok=True)

    def get_original_path(self, filename: str) -> Path:
        """Resolves the absolute path for an original image."""
        date_str = self.extract_date_from_filename(filename)
        date_folder = self.get_date_folder(date_str)
        return self.originals_dir / date_folder / filename

    def get_clip_path(self, filename: str) -> Path:
        """Resolve a visit clip; names start with the date like photo names."""
        return self.clips_dir / self.extract_date_from_filename(filename) / filename

    def get_derivative_path(self, filename: str, type: str = "thumb") -> Path:
        """
        Resolves the absolute path for a derivative.
        type: 'thumb' | 'optimized'
        """
        date_str = self.extract_date_from_filename(filename)
        date_folder = self.get_date_folder(date_str)
        file_stem = Path(filename).stem
        derivative_name = f"{file_stem}.webp"

        if type == "thumb":
            return self.thumbs_dir / date_folder / derivative_name
        elif type == "optimized":
            return self.optimized_dir / date_folder / derivative_name
        else:
            raise ValueError(f"Unknown derivative type: {type}")

    def get_preview_thumb_path(self, filename: str) -> Path:
        """
        Resolves the absolute path for a preview thumbnail.
        Used for orphan images without detection-based crops.
        Preview thumbs are stored alongside detection thumbs in thumbs/ directory.
        """
        date_str = self.extract_date_from_filename(filename)
        date_folder = self.get_date_folder(date_str)
        file_stem = Path(filename).stem
        preview_name = f"{file_stem}_preview.webp"
        return self.thumbs_dir / date_folder / preview_name

    def contained_path(self, candidate: Path, root: Path) -> Path | None:
        """Return ``candidate`` if it resolves inside ``root``, else None.

        Proves containment via resolve()+relative_to so a filename carrying
        traversal segments cannot escape the media roots. Callers must use
        the returned path, not the one they passed in — that is what moves
        the sink off the tainted value.

        The twin of ``web.view_helpers._contained_static_path`` for the
        non-web path that regenerates derivatives. CodeQL does not model
        either of them as a barrier and flags the resolve() below on its
        own; those helper-level alerts are triaged as false positives.
        """
        try:
            resolved = candidate.resolve()
            resolved.relative_to(root.resolve())
        except (ValueError, OSError):
            return None
        return resolved

    def extract_date_from_filename(self, filename: str) -> str:
        """
        Extracts date from standard filename format: YYYYMMDD_HHMMSS_...
        Returns YYYY-MM-DD string.
        """
        parts = filename.split("_")
        if len(parts) > 0 and len(parts[0]) == 8 and parts[0].isdigit():
            ds = parts[0]
            return f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"
        # Fallback or error - application should ensure valid filenames
        # For robustness, try to parse
        return "unknown_date"


# Global Instance - to be initialized by app with config["OUTPUT_DIR"]
_instance = None


def get_path_manager(output_dir: str | None = None) -> PathManager:
    global _instance
    if _instance is None:
        if output_dir is None:
            # Default fallback if called before init
            from config import get_config

            output_dir = get_config()["OUTPUT_DIR"]
        _instance = PathManager(output_dir)
    return _instance
