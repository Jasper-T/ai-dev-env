#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-ai-env:cu12-devel}"
NAME="${NAME:-ai-dev}"
WORKSPACE="$(CDPATH= cd -- "${WORKSPACE:-.}" && pwd -P)"
SHM_SIZE="${SHM_SIZE:-8g}"
TZ="${TZ:-Asia/Shanghai}"

exec docker run -d \
    --platform linux/amd64 \
    --name "$NAME" \
    --hostname "$NAME" \
    --restart unless-stopped \
    --pull=never \
    --init \
    --shm-size "$SHM_SIZE" \
    -e NVIDIA_VISIBLE_DEVICES=void \
    -e TZ="$TZ" \
    -v "$WORKSPACE:/workspace" \
    -w /workspace \
    "$@" \
    --entrypoint /usr/bin/sleep \
    "$IMAGE" infinity
