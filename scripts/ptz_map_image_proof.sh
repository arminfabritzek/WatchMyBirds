#!/usr/bin/env bash
# Prove the camera map inside the real WatchMyBirds image, natively.
#
#   scripts/ptz_map_image_proof.sh image-guided-ptz==0.5.0
#   scripts/ptz_map_image_proof.sh path/to/image_guided_ptz-0.5.0-py3-none-any.whl
#
# Builds the unchanged Dockerfile, adds the package in one small layer
# (watchmybirds:ptz-test-<commit>), adds pytest in a throwaway layer and runs
# the map tests without a network. Emulated runs prove nothing: the package's
# known differences between machines depend on the processor.
set -euo pipefail

package="${1:?package name==version or wheel file}"
root="$(cd "$(dirname "$0")/.." && pwd)"
commit="${PTZ_PROOF_COMMIT:-$(git -C "$root" rev-parse --short HEAD)}"
image="watchmybirds:ptz-test-$commit"
read -r -a docker <<<"${DOCKER:-docker}"

layer="$(mktemp -d)"
trap 'rm -r -- "${layer:?}"' EXIT
wanted="$package"
if [[ -f "$package" ]]; then
    cp "$package" "$layer/"
    wanted="/tmp/package/$(basename "$package")"
fi
printf '%s\n' "$wanted" >"$layer/wanted.txt"

"${docker[@]}" build --build-arg "GIT_COMMIT=$commit" \
    --build-arg "VERSION=ptz-test-$commit" -t "watchmybirds:ptz-base-$commit" "$root"

# Everything the package needs is already in the image; --no-deps would hide
# a missing one, so pip may only report "already satisfied".
"${docker[@]}" build -t "$image" -f - "$layer" <<DOCKER
FROM watchmybirds:ptz-base-$commit
COPY . /tmp/package/
RUN pip freeze --exclude image-guided-ptz | sort > /tmp/before.txt \\
    && pip install --no-cache-dir --only-binary=:all: -r /tmp/package/wanted.txt \\
    && pip freeze --exclude image-guided-ptz | sort > /tmp/after.txt \\
    && diff /tmp/before.txt /tmp/after.txt \\
    && rm -r /tmp/package /tmp/before.txt /tmp/after.txt
DOCKER

"${docker[@]}" build -t "$image-pytest" - <<DOCKER
FROM $image
RUN pip install --no-cache-dir pytest
DOCKER

"${docker[@]}" run --rm --network none --entrypoint python \
    -v "$root/tests:/app/tests:ro" -v "$root/pyproject.toml:/app/pyproject.toml:ro" \
    -e OUTPUT_DIR=/tmp/output -e MODEL_BASE_PATH=/tmp/models \
    "$image-pytest" -c '
import platform, sys, cv2, image_guided_ptz, importlib.metadata as m
print(platform.machine(), "python", sys.version.split()[0], "opencv", cv2.__version__,
      "image-guided-ptz", m.version("image-guided-ptz"))'

# One container per file: they do not depend on each other.
failed=0
pids=()
for test in "$root"/tests/test_ptz_map_*.py "$root/tests/test_ptz_owner.py"; do
    "${docker[@]}" run --rm --network none --entrypoint python \
        -v "$root/tests:/app/tests:ro" -v "$root/pyproject.toml:/app/pyproject.toml:ro" \
        -e OUTPUT_DIR=/tmp/output -e MODEL_BASE_PATH=/tmp/models \
        "$image-pytest" -m pytest -q -p no:cacheprovider -rs "tests/$(basename "$test")" \
        >"$layer/$(basename "$test").log" 2>&1 &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
for log in "$layer"/*.log; do
    echo "== $(basename "$log" .log)"
    grep -E '^(FAILED|ERROR|SKIPPED|E  )|(passed|failed|skipped|error).* in ' "$log" || tail -20 "$log"
done
echo "image: $image"
exit "$failed"
