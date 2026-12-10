#!/usr/bin/env bash
set -euo pipefail

TARGET="${TARGET:-devel}"
CUDA="${CUDA:-12}"
case "$CUDA:$TARGET" in
    12:runtime|12:devel) DOCKERFILE=Dockerfile ;;
    11:runtime|11:devel) DOCKERFILE=Dockerfile.cu11 ;;
    11:*|12:*)
        printf 'Invalid TARGET %s. Use runtime or devel.\n' "$TARGET" >&2
        exit 1
        ;;
    *)
        printf 'Invalid CUDA %s. Use 11 or 12.\n' "$CUDA" >&2
        exit 1
        ;;
esac
IMAGE="${IMAGE:-ai-env:cu$CUDA-$TARGET}"
BUILD_CONTEXT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

exec docker build \
    --platform linux/amd64 \
    --file "$BUILD_CONTEXT/$DOCKERFILE" \
    --target "$TARGET" \
    --tag "$IMAGE" \
    "$@" \
    "$BUILD_CONTEXT"
