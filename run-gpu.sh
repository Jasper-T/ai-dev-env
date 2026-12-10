#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-ai-env:cu12-devel}"
NAME="${NAME:-ai-dev}"
WORKSPACE="$(CDPATH= cd -- "${WORKSPACE:-.}" && pwd -P)"
SHM_SIZE="${SHM_SIZE:-8g}"
TZ="${TZ:-Asia/Shanghai}"
GPU="${GPU:-all}"

if [[ "$GPU" == all ]]; then
    GPU_REQUEST=all
elif [[ "$GPU" =~ ^[0-9]+$ ]]; then
    GPU_REQUEST="\"device=$GPU\""
elif [[ "$GPU" =~ ^\[([0-9]+(,[0-9]+)*)\]$ ]]; then
    GPU_REQUEST="\"device=${BASH_REMATCH[1]}\""
else
    printf 'Invalid GPU value %s. Use all, a single index (0), or a list ([0,1]).\n' "$GPU" >&2
    exit 1
fi

tensorrt_lib_dir=/opt/venv/lib/python3.12/site-packages/tensorrt_libs
image_library_path="$(docker image inspect \
    --format '{{range .Config.Env}}{{if eq (index (split . "=") 0) "LD_LIBRARY_PATH"}}{{println .}}{{end}}{{end}}' \
    "$IMAGE")"
image_library_path="${image_library_path#LD_LIBRARY_PATH=}"
if [[ ":$image_library_path:" != *":$tensorrt_lib_dir:"* ]]; then
    image_library_path="${image_library_path:+$image_library_path:}$tensorrt_lib_dir"
fi

exec docker run -d \
    --platform linux/amd64 \
    --name "$NAME" \
    --hostname "$NAME" \
    --restart unless-stopped \
    --pull=never \
    --init \
    --gpus "$GPU_REQUEST" \
    --shm-size "$SHM_SIZE" \
    -e TZ="$TZ" \
    -e "LD_LIBRARY_PATH=$image_library_path" \
    -v "$WORKSPACE:/workspace" \
    -w /workspace \
    "$@" \
    --entrypoint /usr/bin/sleep \
    "$IMAGE" infinity
