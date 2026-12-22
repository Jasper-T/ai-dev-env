# ai-dev-env

面向 Linux x86_64 的 CUDA 开发和推理镜像。`ai-env:cu12-runtime` 提供推理和 HTTP 服务依赖，供业务镜像安装自己的应用和配置服务入口。`ai-env:cu12-devel` 在同一运行环境上加入训练、导出和调试工具。`ai-env:cu11-devel` 为使用 CUDA 11 的 ONNX Runtime 项目提供开发环境。CPU 和 GPU 脚本将业务项目目录挂载到容器的 `/workspace`。

## 构建与启动

主机需要支持 `linux/amd64` 的 Docker 和 BuildKit。GPU 模式需要可访问 NVIDIA GPU 的 Docker 主机、兼容 CUDA 12.9 的驱动及 NVIDIA Container Toolkit。CPU 模式支持在有 amd64 仿真的 Docker 上运行。

```bash
AI_DEV_ENV="$HOME/code/ai-dev-env"
"$AI_DEV_ENV/build.sh"                 # ai-env:cu12-devel
TARGET=runtime "$AI_DEV_ENV/build.sh"  # ai-env:cu12-runtime

cd /path/to/project
"$AI_DEV_ENV/run-cpu.sh"
docker exec -it ai-dev bash
```

从仓库外执行构建脚本时，仍使用脚本所在的目录作为构建上下文。启动脚本默认挂载执行时所在的目录。脚本在后台启动容器，配置了 `unless-stopped` 重启策略，仅使用当前 Docker 主机上已有的镜像。可以用 `docker rm -f ai-dev` 移除默认容器，或指定不同的名称同时运行多个项目。

```bash
GPU='[0,1]' NAME=my-project-gpu SHM_SIZE=16g \
  WORKSPACE=/path/to/project "$AI_DEV_ENV/run-gpu.sh"
docker exec -it my-project-gpu bash
```

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `CUDA` | `12` | 构建用 CUDA 主版本，可设为 `11` |
| `TARGET` | `devel` | 构建目标，也可设为 `runtime` |
| `IMAGE` | 构建用 `ai-env:cu${CUDA}-$TARGET`，启动用 `ai-env:cu12-devel` | 本地镜像标签 |
| `WORKSPACE` | 当前目录 | 宿主项目目录，支持相对路径 |
| `NAME` | `ai-dev` | 容器名和主机名 |
| `GPU` | `all` | GPU 脚本使用的设备，可设为 `0` 或 `'[0,1]'` |
| `SHM_SIZE` | `8g` | 容器共享内存 |
| `TZ` | `Asia/Shanghai` | 容器时区环境变量 |

脚本参数传给 Docker，可用于构建日志、端口转发或 GPU 分析配置。

```bash
IMAGE=ai-env:cu12-devel-experiment "$AI_DEV_ENV/build.sh" --progress=plain
IMAGE=ai-env:cu12-devel-experiment NAME=my-project \
  "$AI_DEV_ENV/run-cpu.sh" -p 127.0.0.1:8000:8000
```

GPU 容器默认使用 Docker 的 `bridge` 网络。在 Linux 上，如果容器需要通过 `127.0.0.1` 访问宿主机服务，可以在创建容器时启用主机网络。

```bash
GPU=0 NAME=ai-dev-host "$AI_DEV_ENV/run-gpu.sh" --network=host
```

主机网络模式下，容器和宿主机共用网络，Docker 会忽略 `-p` 端口映射。启动 JupyterLab 等服务前，请确认宿主机端口未被占用。多人共用服务器时，建议保留默认网络，按需用 `-p 127.0.0.1:8888:8888` 将容器服务映射到宿主机本地端口。

需要采集 Nsight Systems 的 CPU 调用栈时，可根据宿主机 CPU 编号为 GPU 脚本传入 `--cpuset-cpus=4-7 --cap-add=SYS_ADMIN`。在容器内用 `nsys status --environment` 检查采样权限。采集报告可写到 `/workspace` 下的项目目录。

## CUDA 11 开发镜像

```bash
CUDA=11 "$AI_DEV_ENV/build.sh"
# CUDA=11 TARGET=runtime "$AI_DEV_ENV/build.sh"  # ai-env:cu11-runtime

cd /path/to/project
IMAGE=ai-env:cu11-devel NAME=ai-dev-cu11 "$AI_DEV_ENV/run-cpu.sh"
docker exec -i ai-dev-cu11 python - --cuda 11.8 < "$AI_DEV_ENV/scripts/smoke.py"
```

| 组件 | 版本与来源 |
| --- | --- |
| 系统和 CUDA | 官方 `nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04`，固定镜像索引 digest，构建选择 Linux amd64 |
| Python 和 uv | uv 管理的 CPython 3.12、uv 0.12.5 |
| ONNX Runtime GPU | 1.18.1，固定 PyPI 的 CUDA 11/cuDNN 8 wheel 及 SHA256，与 `ai-inference[onnx-gpu-cu11]` 匹配 |
| NumPy 和 OpenCV Headless | 1.26.4、4.11.0.86 |
| PyTorch 和 torchvision | 2.3.1+cu118、0.18.1+cu118，PyTorch 官方 cu118 wheel |
| ONNX | 1.16.2，默认 IR 10、opset 21 |
| TensorRT 和 `trtexec` | 10.0.1（CUDA 11.8 APT 包版本为 `10.0.1.6-1+cuda11.8`） |
| HTTP 服务 | `fastapi[standard]` |

CUDA 11 的 `runtime` 阶段安装 `requirements/requirements.cu11.runtime.txt` 并注册 TensorRT 动态库，同时安装匹配的 `trtexec`。`devel` 阶段在已安装版本的约束下解析 `requirements/requirements.cu11.dev.txt`，并将带哈希的结果保存在 `/opt/pylock.ai-dev-env.toml`。开发镜像沿用 CUDA 12 的通用 Linux 调试工具、`gh`、`grpcurl`、Node.js 和编码 CLI，并使用 NVIDIA 为 CUDA 11.8 打包的 Nsight Systems 2022.4.2。

GPU 验收需要 Linux amd64 NVIDIA 主机、NVIDIA Container Toolkit，以及满足 CUDA 11.8 和 TensorRT 10.0.1 要求的驱动和 GPU。以下检查分别用 ORT 的 CUDA 和 TensorRT 执行 `Relu`，另外执行 PyTorch CUDA 张量运算。ORT 检查禁用 CPU 回退并确认输出位于 CUDA 设备。

```bash
IMAGE=ai-env:cu11-devel NAME=ai-dev-cu11-gpu GPU=0 "$AI_DEV_ENV/run-gpu.sh"
docker exec ai-dev-cu11-gpu nvidia-smi
docker exec ai-dev-cu11-gpu trtexec --help
docker exec -i ai-dev-cu11-gpu python - --cuda 11.8 --gpu < "$AI_DEV_ENV/scripts/smoke.py"
```

## Nsight Systems 验收

在 GPU 宿主机上运行，默认使用本地 `ai-env:cu12-devel` 和 GPU 0。`IMAGE` 可覆盖按 `CUDA` 选择的镜像标签。每次运行会在当前目录创建独立的 `nsys-check.*` 目录，保存日志、Trace、SQLite 和 CSV 报告。

```bash
"$AI_DEV_ENV/scripts/check-ai-env-nsys.sh"
CUDA=11 "$AI_DEV_ENV/scripts/check-ai-env-nsys.sh"
```

## CUDA 12 软件栈与依赖

| 组件 | 版本 |
| --- | --- |
| 系统和 CUDA | Ubuntu 24.04、CUDA 12.9.2、cuDNN 9.10.2 |
| Python 和 uv | uv 管理的 CPython 3.12、uv 0.12.5 |
| PyTorch 和 torchvision | 2.10.0+cu129、0.25.0+cu129 |
| ONNX 和 ONNX Runtime GPU | 1.20.1、1.24.1 |
| TensorRT 和 `trtexec` | 10.16.0.72 |
| NumPy 和 OpenCV Headless | 2.5.5、4.11.0.86 |
| Ultralytics Headless | 8.4.228 |
| Node.js 和 grpcurl | 24.23.0、1.9.4 |

`devel` 还包含 gdb、Nsight Systems、`gh`、gRPC Python 工具、JupyterLab、训练和模型导出工具，以及 Claude Code、OpenCode 和 Codex 的 CLI。各账号、凭据及用户配置在使用端单独管理。

CUDA 12.9 的 `devel` 镜像为 root 用户预装了 NVIDIA 随包提供的 `nsight-systems` Skill。Codex 的 `/root/.agents/skills/nsight-systems` 和 Claude Code 的 `/root/.claude/skills/nsight-systems` 都是直接指向 NVIDIA 安装目录下该 Skill 的软链接。挂载宿主机配置目录时，请避免覆盖这两个路径。

两个 Dockerfile 使用相同的阶段和检查顺序。CUDA 12 使用同一验收脚本，将 `--cuda` 设为 `12.9`。

`requirements/requirements.runtime.txt` 固定推理、CUDA 和图像处理依赖的版本，TensorRT 的官方 wheel 使用直链。HTTP 服务使用 `fastapi[standard]`，由 FastAPI 的可选依赖组引入 Uvicorn、表单解析和 HTTP 客户端。配置、校验和日志的直接依赖允许在当前小版本内更新，uv 会根据上游约束安装间接依赖并检查兼容性。修改依赖后，对两个镜像重新构建和验收。两个 CUDA 版本都在 `runtime` 阶段从匹配 TensorRT 版本的 `libnvinfer-bin` 包中仅提取 `trtexec`，复用 wheel 提供的动态库。`devel` 直接继承该工具。

`requirements/requirements.dev.txt` 按训练、导出、测试等用途声明 `devel` 新增的依赖。Dockerfile 以已安装的运行版本为约束，沿用固定的时间截止点解析开发依赖，将带哈希的解析结果写入开发镜像的 `/opt/pylock.ai-dev-env.toml`。Ubuntu APT 和未固定版本的 npm 工具由各自的软件源解析。

业务仓库自行管理源码、项目依赖和锁文件。镜像 Python 环境位于 `/opt/venv`，开发镜像设置了 `UV_NO_SYNC=1`。需要向镜像环境添加项目包时，可以在容器内执行项目的安装命令。需要运行 `uv sync` 并保留镜像里的工具时，使用 `UV_PROJECT_ENVIRONMENT=/workspace/.venv uv sync` 创建项目自己的环境。

保存经过验证的镜像时，可用 `IMAGE` 指定版本标签，记录对应 Git 提交和软件栈。生产部署可使用已验收镜像的 digest。

## 离线提取 runtime

[extract-runtime.py](scripts/extract-runtime.py) 从本地 devel 镜像或 `docker save` 归档提取 runtime，直接导入本机 Docker，不生成新的 tar 文件。脚本仅使用 Python 3 标准库（建议 3.8 或更高版本），无需联网或启动容器。

以下命令在仓库根目录执行。部署到服务器时只需复制这一个脚本，在脚本所在目录用 `python3 extract-runtime.py` 替换下例中的 `./scripts/extract-runtime.py`。如需指定解释器，直接用其路径替换 `python3`。

### 从本地镜像提取

按需选择一条命令。原镜像入口的镜像名仍作为位置参数传入。

```bash
# 默认从 ai-env:cu12-devel 提取 ai-env:cu12-runtime
./scripts/extract-runtime.py

# 从 ai-env:cu11-devel 提取 ai-env:cu11-runtime
./scripts/extract-runtime.py --cuda 11

# 指定源镜像和目标标签
./scripts/extract-runtime.py my-env:devel -t my-env:runtime
```

### 从 tar 文件提取

原 tar 入口的文件路径现在需加 `--tar`，不能同时传入镜像名。无需预先加载 devel 镜像。

```bash
# 先检查版本、分层和目标名称，这一步无需 Docker
./scripts/extract-runtime.py --tar /data/devel.tar --dry-run

# 确认后导入本机 Docker
./scripts/extract-runtime.py --tar /data/devel.tar
```

### 参数与默认值

运行 `./scripts/extract-runtime.py --help` 查看用法。命令行参数优先于对应的环境变量。

| 参数 | 环境变量 | 作用 |
| --- | --- | --- |
| `image` | `IMAGE` | 指定本地源镜像。两者都未设置时按 CUDA 版本选择，默认使用 `ai-env:cu12-devel`。 |
| `--tar FILE` | 无 | 读取单镜像归档，忽略 `IMAGE`。 |
| `--cuda 11` 或 `--cuda 12` | `CUDA` | 校验源镜像的 `CUDA_VERSION`。未指定时自动识别。 |
| `-t` 或 `--target` | `TARGET` | 指定 `repo:tag`。默认生成 `ai-env:cu11-runtime` 或 `ai-env:cu12-runtime`。 |
| `--dry-run` | `DRY_RUN=1` | 仅检查版本和分层，显示目标名称，不检查目标是否存在，也不导入。 |

正式导入时若目标标签已存在，脚本会停止。可用 `-t` 指定新标签。

只处理可信的本项目 Linux amd64 镜像。脚本依赖两个 Dockerfile 中的阶段边界和配置，无法处理 `docker export` 导出的文件系统或丢失构建历史的镜像。提取时分两遍读取源数据，配置和层清单保存在内存中，镜像数据通过管道进入 `docker image load`。Docker 自身仍需要导入空间。导入后核对层摘要、环境变量、工作目录和启动配置，重建的镜像 ID 可能与原始 runtime 不同。

## 配置 OpenCode

在需要使用 OpenCode 的 Linux 环境中，先设置并导出 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`，再从仓库根目录运行以下命令。请使用可信的 HTTPS 接口，脚本会携带密钥请求该地址下的 `/models`。

```bash
bash scripts/set-api.sh
```

脚本将模型合并到 `internal` 提供方，保留已有模型设置和默认模型。它根据现有配置选择 `provider` 或 `providers` 字段。新配置默认使用 `providers`，需要 `provider` 时可用 `OPENCODE_MAJOR=1 bash scripts/set-api.sh`。

配置目录为 `${XDG_CONFIG_HOME:-$HOME/.config}/opencode`。脚本只解析严格 JSON，包括扩展名为 `.jsonc` 的文件。**密钥以明文写入配置，更新前的备份也可能含有密钥。** 脚本将两者的权限设为 `600`，请勿共享或提交这些文件。

## 目录

- `requirements/` 存放两个 CUDA 版本的开发和推理依赖。
- `scripts/` 包含离线镜像提取工具、[环境检查](scripts/smoke.py) 和 [Nsight Systems 验证](scripts/check-ai-env-nsys.sh)。
- `docs/` 提供 [计算机视觉](docs/profiling_cv.md) 和 [大语言模型](docs/profiling_llm.md) 性能分析示例。
