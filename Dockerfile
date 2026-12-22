FROM ghcr.io/astral-sh/uv:0.12.5 AS uv

FROM node:24.23.0-bookworm-slim AS node-tools

FROM nvidia/cuda:12.9.2-cudnn-devel-ubuntu24.04 AS runtime

RUN test "$(dpkg --print-architecture)" = amd64 \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        libglib2.0-0t64 \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

WORKDIR /opt/ai-dev-env

COPY requirements/requirements.runtime.txt ./
ARG PYTHON_LOCK_CUTOFF=2026-12-07T00:00:00Z
RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install 3.12 \
    && uv venv --python 3.12 --managed-python "$VIRTUAL_ENV" \
    && NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP=1 UV_LINK_MODE=copy uv pip install \
        --exclude-newer "$PYTHON_LOCK_CUTOFF" -r requirements.runtime.txt \
    && uv pip check

# Expose the TensorRT wheel libraries to ONNX Runtime and downstream tools.
RUN trt_lib="$(find /opt/venv/lib/python3.12/site-packages -name 'libnvinfer.so.10*' -print -quit)" \
    && test -n "$trt_lib" \
    && dirname "$trt_lib" > /etc/ld.so.conf.d/ai-dev-env.conf \
    && ldconfig

ENV LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${VIRTUAL_ENV}/lib/python3.12/site-packages/tensorrt_libs"

RUN python - <<'PYTHON'
from ctypes import CDLL

import cv2
import fastapi
import onnxruntime as ort
import python_multipart
import tensorrt
import uvicorn
from cuda.bindings import driver

CDLL("libcudnn.so.9")
CDLL("libcudart.so.12")
CDLL("libnvinfer.so.10")
assert {"CUDAExecutionProvider", "TensorrtExecutionProvider"} <= set(ort.get_available_providers())
PYTHON

# Extract only trtexec and reuse the TensorRT wheel libraries.
RUN apt-get update \
    && trtexec_dir="$(mktemp -d)" \
    && tensorrt_version="$(python -c 'from importlib.metadata import version; print(version("tensorrt-cu12"))')" \
    && (cd "$trtexec_dir" && apt-get download "libnvinfer-bin=${tensorrt_version}-1+cuda12.9") \
    && dpkg-deb -x "$trtexec_dir"/libnvinfer-bin_*.deb "$trtexec_dir/extracted" \
    && install -m 0755 "$trtexec_dir/extracted/usr/src/tensorrt/bin/trtexec" /usr/local/bin/trtexec \
    && rm -rf "$trtexec_dir" \
    && trtexec --help >/dev/null \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
CMD ["bash"]

FROM runtime AS devel

WORKDIR /opt/ai-dev-env

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        gdb \
        libdw1t64 \
        git \
        gpg \
        vim \
        less \
        ripgrep \
        jq \
        file \
        unzip \
        iproute2 \
        iputils-ping \
        dnsutils \
        procps \
        lsof \
        strace \
        binutils \
    && gdb --version \
    && python -c 'import ctypes; ctypes.CDLL("libdw.so.1")' \
    && rm -rf /var/lib/apt/lists/*

# Register the NVIDIA DevTools repository for Ubuntu 24.04.
RUN nvidia_devtools_repo=https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64 \
    && curl -fsSL "$nvidia_devtools_repo/nvidia.pub" -o /tmp/nvidia-devtools.pub \
    && gpg --batch --dearmor -o /etc/apt/keyrings/nvidia-devtools.gpg /tmp/nvidia-devtools.pub \
    && rm /tmp/nvidia-devtools.pub \
    && printf '%s\n' \
        'Types: deb' \
        "URIs: $nvidia_devtools_repo" \
        'Suites: /' \
        'Signed-By: /etc/apt/keyrings/nvidia-devtools.gpg' \
        > /etc/apt/sources.list.d/nvidia-devtools.sources

# Install Nsight Systems and share its bundled skill with Codex and Claude Code.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends nsight-systems-cli \
    && nsys --version \
    && set -- /opt/nvidia/nsight-systems-cli/*/skills/nsight-systems \
    && test "$#" -eq 1 && test -s "$1/SKILL.md" \
    && mkdir -p /root/.agents/skills /root/.claude/skills \
    && ln -s "$1" /root/.agents/skills/nsight-systems \
    && ln -s "$1" /root/.claude/skills/nsight-systems \
    && test -s /root/.agents/skills/nsight-systems/SKILL.md \
    && test -s /root/.claude/skills/nsight-systems/SKILL.md \
    && rm -rf /var/lib/apt/lists/*

# Install the GitHub and gRPC command-line clients.
RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
        -o /etc/apt/keyrings/github-cli.gpg \
    && printf '%s\n' \
        'Types: deb' \
        'URIs: https://cli.github.com/packages' \
        'Suites: stable' \
        'Components: main' \
        'Signed-By: /etc/apt/keyrings/github-cli.gpg' \
        > /etc/apt/sources.list.d/github-cli.sources \
    && curl -fsSL https://github.com/fullstorydev/grpcurl/releases/download/v1.9.4/grpcurl_1.9.4_linux_amd64.deb \
        -o /tmp/grpcurl.deb \
    && echo 'c0f3213a3b9ccdf88b005eb91c406c1c0186fbdc3115385907d8cced6313cf41  /tmp/grpcurl.deb' \
        | sha256sum --check \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gh /tmp/grpcurl.deb \
    && rm /tmp/grpcurl.deb \
    && gh --version \
    && grpcurl -version \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/requirements.dev.txt ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip list --format freeze > /tmp/runtime-constraints.txt \
    && uv pip compile --python "$VIRTUAL_ENV/bin/python" --torch-backend cu129 \
        --only-binary :all: \
        --exclude-newer "$PYTHON_LOCK_CUTOFF" \
        --exclude-newer-package torch=false \
        --exclude-newer-package torchvision=false \
        --constraint /tmp/runtime-constraints.txt \
        --generate-hashes --format pylock.toml --output-file /opt/pylock.ai-dev-env.toml \
        requirements.dev.txt \
    && UV_LINK_MODE=copy uv pip install --require-hashes --no-deps -r /opt/pylock.ai-dev-env.toml \
    && rm /tmp/runtime-constraints.txt \
    && uv pip check \
    && python -m debugpy --version

RUN python - <<'PYTHON'
import onnxscript
import onnxsim
import onnxslim
from grpc_health.v1 import health
from grpc_reflection.v1alpha import reflection
from grpc_tools import protoc
from ultralytics import YOLO
PYTHON

RUN --mount=type=bind,source=scripts/smoke.py,target=/tmp/smoke.py \
    python /tmp/smoke.py --cuda 12.9 && nvcc --version

# Keep coding CLI updates independent of the GPU dependency layers.
COPY --from=node-tools /usr/local/bin/node /usr/local/bin/
COPY --from=node-tools /usr/local/lib/node_modules/npm/ /usr/local/lib/node_modules/npm/

RUN --mount=type=cache,target=/root/.npm \
    ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && node --version \
    && npm --version \
    && npm install --global --include=optional \
        @anthropic-ai/claude-code \
        @opencode/cli \
        @openai/codex \
    && claude --version \
    && opencode --version \
    && codex --version \
    && npm cache clean --force

# Keep the image's Python environment when running project commands.
ENV UV_NO_SYNC=1
WORKDIR /workspace
CMD ["bash"]
