#!/usr/bin/env bash
# Stops a release build unless the merged commit already carries its final version and
# notes: release_is_final.sh <version> [repo_root]
set -euo pipefail

version="${1:?usage: release_is_final.sh <version> [repo_root]}"
version="${version#v}"
repo_root="${2:-.}"
found="$(tr -d '[:space:]' < "$repo_root/APP_VERSION")"

if [[ "$found" != "$version" ]]; then
  echo "ERROR: this release is ${version}, but APP_VERSION says ${found}." >&2
  echo "Set APP_VERSION and run scripts/finalize_changelog.py in a pull request first." >&2
  exit 1
fi

if [[ -z "$(bash "$repo_root/scripts/changelog_section.sh" "$version" "$repo_root/CHANGELOG.md")" ]]; then
  echo "ERROR: CHANGELOG.md has no notes under '## ${version}'." >&2
  echo "Run scripts/finalize_changelog.py ${version} <date> in a pull request first." >&2
  exit 1
fi

if [[ -n "$(bash "$repo_root/scripts/changelog_section.sh" Unreleased "$repo_root/CHANGELOG.md")" ]]; then
  echo "ERROR: CHANGELOG.md still has notes under '## Unreleased'; this release would miss them." >&2
  echo "Move them under '## ${version}' in a pull request first." >&2
  exit 1
fi

echo "APP_VERSION and CHANGELOG.md are final for ${version}."
