"""A release pull request carries its final version and notes; the build commits nothing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.finalize_changelog import finalize_changelog
from scripts.prepare_release_changelog import prepare_release_changelog

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/build-release.yml"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _commit(repo: Path, subject: str) -> None:
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=T", "-c", "user.email=t@e.org", "commit", "-m", subject)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """After 0.5.4, with notes of the next release that nobody finished yet."""
    (tmp_path / "scripts").mkdir()
    for name in ("changelog_section.sh", "version_info.sh"):
        shutil.copy(ROOT / "scripts" / name, tmp_path / "scripts" / name)
    (tmp_path / "APP_VERSION").write_text("0.5.4\n")
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## Unreleased\n\n- New feature.\n\n## 0.5.4 - 2026-09-01\n\n- Old.\n"
    )
    _git(tmp_path, "init")
    _commit(tmp_path, "initial")
    _git(tmp_path, "tag", "v0.5.4")
    (tmp_path / "feature.txt").write_text("new\n")
    _commit(tmp_path, "feat: new feature")
    return tmp_path


def _version(repo: Path) -> str:
    script = str(ROOT / "scripts/version_info.sh")
    return subprocess.check_output(
        ["bash", script, "release-version", str(repo), "HEAD"], text=True
    ).strip()


def _check(repo: Path, version: str) -> subprocess.CompletedProcess[str]:
    script = str(ROOT / "scripts/release_is_final.sh")
    return subprocess.run(
        ["bash", script, version, str(repo)], capture_output=True, text=True
    )


def _finish(repo: Path, version: str) -> None:
    (repo / "APP_VERSION").write_text(f"{version}\n")
    finalize_changelog(repo / "CHANGELOG.md", version, "2026-09-02")
    _commit(repo, "release")


def test_the_finished_pull_request_gives_the_same_version_and_notes(repo: Path) -> None:
    before = _version(repo)
    _finish(repo, before)

    assert before == _version(repo) == "0.5.5"
    assert _check(repo, "0.5.5").returncode == 0
    assert prepare_release_changelog(repo, "0.5.5") == "- New feature."


def test_a_second_run_after_the_tag_still_passes(repo: Path) -> None:
    _finish(repo, "0.5.5")
    _git(repo, "tag", "v0.5.5")

    assert _version(repo) == "0.5.5"
    assert _check(repo, "v0.5.5").returncode == 0


def test_stops_when_the_version_is_not_final(repo: Path) -> None:
    result = _check(repo, _version(repo))

    assert result.returncode == 1
    assert "APP_VERSION says 0.5.4" in result.stderr


def test_stops_when_the_notes_are_still_unreleased(repo: Path) -> None:
    (repo / "APP_VERSION").write_text("0.5.5\n")

    result = _check(repo, "0.5.5")

    assert result.returncode == 1
    assert "no notes under '## 0.5.5'" in result.stderr


def test_stops_when_a_later_change_added_notes(repo: Path) -> None:
    _finish(repo, "0.5.5")
    changelog = repo / "CHANGELOG.md"
    changelog.write_text(
        changelog.read_text().replace("## Unreleased\n", "## Unreleased\n\n- Late.\n")
    )

    result = _check(repo, "0.5.5")

    assert result.returncode == 1
    assert "still has notes under '## Unreleased'" in result.stderr


def test_the_workflow_checks_first_and_pushes_nothing() -> None:
    workflow = WORKFLOW.read_text()

    assert "git push" not in workflow
    assert "git commit" not in workflow
    assert workflow.index("release_is_final.sh") < workflow.index(
        "Build Golden Base Image"
    )
