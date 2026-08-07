#!/bin/bash
# Runs perception_test (correctness checks + fp32/int8/int4 x 1/2/4-thread benchmark).
# Usage: ./test.sh [models_dir] [image_path]
#   models_dir  - default /root/models/vision
#   image_path  - default <repo>/scripts/dog.png
# Finds the most recently built perception_test under build/ (run ./build.sh <type> <link>
# build first if none exists).
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODELS_DIR="${1:-/root/models/vision}"
IMAGE_PATH="${2:-$SCRIPT_DIR/scripts/dog.png}"

BINARY="$(find "$SCRIPT_DIR/build" -type f -name perception_test -printf '%T@ %p\n' 2>/dev/null \
    | sort -rn | head -n1 | cut -d' ' -f2-)"

if [[ -z "$BINARY" ]]; then
    echo "No perception_test binary found under build/ -- run ./build.sh <type> <link> build first." >&2
    exit 1
fi

exec "$BINARY" "$MODELS_DIR" "$IMAGE_PATH"
