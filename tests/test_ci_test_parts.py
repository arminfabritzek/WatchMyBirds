"""The CI job `pytest` runs in parts: together they must be every test file, once."""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
JOBS = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text())["jobs"]
PARTS = JOBS["pytest-part"]["strategy"]["matrix"]["part"]


def _files(part: str) -> list[str]:
    script = str(ROOT / "scripts/ci_test_part.sh")
    return subprocess.check_output(["bash", script, part], text=True).split()


def test_every_test_file_is_in_exactly_one_part() -> None:
    parts = {part: _files(part) for part in PARTS}
    everything = sorted(
        str(path.relative_to(ROOT)) for path in (ROOT / "tests").rglob("test_*.py")
    )

    assert all(parts.values())
    assert sorted(file for files in parts.values() for file in files) == everything


def test_an_unknown_part_fails() -> None:
    script = str(ROOT / "scripts/ci_test_part.sh")

    assert subprocess.run(["bash", script, "typo"], capture_output=True).returncode == 2


def test_the_job_named_pytest_fails_unless_every_part_passed() -> None:
    job = JOBS["pytest"]
    (step,) = job["steps"]

    assert job["if"] == "always()"  # a skipped job counts as passed on GitHub
    assert job["needs"] == ["pytest-part"]
    assert step["env"] == {"PARTS": "${{ needs.pytest-part.result }}"}
    for result, code in (
        ("success", 0),
        ("failure", 1),
        ("cancelled", 1),
        ("skipped", 1),
    ):
        done = subprocess.run(["bash", "-c", step["run"]], env={"PARTS": result})
        assert done.returncode == code
