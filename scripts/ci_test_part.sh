#!/usr/bin/env bash
# The test files of one part of the CI job `pytest`: ci_test_part.sh rest|map-dark|map-home|map-other
#
# The camera map tests drive a simulated camera and take most of the time. Every test file is in
# exactly one part (tests/test_ci_test_parts.py), a new one lands in `rest` or `map-other`.
set -euo pipefail

cd "$(dirname "$0")/.."
all="$(find tests -name 'test_*.py' | LC_ALL=C sort)"
dark='/test_ptz_map_(infrared|night)\.py$'
home='/test_ptz_map_(home_preset[a-z_]*|waiting)\.py$'

case "${1:-}" in
  rest) grep -Ev '/test_ptz_map_' <<<"$all" ;;
  map-dark) grep -E "$dark" <<<"$all" ;;
  map-home) grep -E "$home" <<<"$all" ;;
  map-other) grep -E '/test_ptz_map_' <<<"$all" | grep -Ev "$dark|$home" ;;
  *) echo "usage: ci_test_part.sh rest|map-dark|map-home|map-other" >&2; exit 2 ;;
esac
