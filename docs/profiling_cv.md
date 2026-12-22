# NVIDIA Profiling — CV 小模型（YOLO11 + FastAPI）

> Case ID 标识一组确定的场景、部署与负载配置。同一配置的重复测试沿用 Case ID。每次基准、重复测试或 Profiler 采集单独分配 Run ID。
> Run ID 格式为 `YYYYMMDD-HH-NN`。日期和小时取运行开始时的北京时间（UTC+8），使用 24 小时制。同一归档根目录内，两位流水号按小时从 `01` 起顺排，例如 `20261211-14-01`。
> 同一 Case 的完整配置只在首个 Run 的 `profiling.md` 第 1 节记录。后续 Run 在第 0 节引用配置来源 Run ID，只填写本次执行信息、结果和证据。模型、部署或负载等影响对比的配置改变时，分配新的 Case ID。
> 每次运行使用独立的 Run ID 目录。原始文件按来源归档，结果表通过 Case ID / Run ID 和第 9 节的证据引用格式定位文件。
> `待填写` 表示尚未实测，`N/A` 表示不适用。验收使用测试前约定的业务 SLO。
> 测试顺序：环境确认 → 正确性验证 → 无 Profiler 基线与资源监控 → nsys → ncu（按需） → 优化 → 无 Profiler 回归 → 结论。

## 0. 测试基本信息

| 项目 | 记录 |
|---|---|
| Run ID / 实际开始时间（含时区） | 待填写 |
| Case ID / 运行类型（基准 / Profiler / 回归等） | 待填写 |
| 配置来源 Run ID（首个 Run 填本次 ID） | 待填写 |
| 对应基线 Case ID / Run ID（如适用） | 待填写 |
| 测试人 | 待填写 |
| 稳态起止时间（含时区，无稳态填 N/A） | 待填写 |
| 实际执行脚本路径 / 本次偏差或异常 | 待填写 |

第 3、4 节共用这里的稳态时间窗。若工具汇总覆盖的样本范围不同，在结果旁说明统计口径。跨机器关联采样时使用同步时钟。

## 1. Case 配置（仅首个 Run 填写）

实际配置以归档根目录下的 `<配置来源 Run ID>/profiling.md` 第 1 节为准。第 2 节的矩阵用于选择场景和负载，命令示例按实际配置调整。后续 Run 继续采集本次证据，在第 0 节记录运行差异。

### 1.1 宿主机

在宿主机采集环境日志（Bash）。来源标识及归档方式见第 9 节。

```bash
mkdir -p results/env/host-01
{
  date -Iseconds
  uname -a
  nvidia-smi
  nvidia-smi topo -m
  lscpu
  free -h
  docker version
} 2>&1 | tee results/env/host-01/host.txt
```

| 项目 | 实际配置 |
|---|---|
| GPU 型号 / 数量 / 每卡显存 / UUID | 待填写 |
| Driver / GPU 时钟与功耗上限 / MIG / MPS | 待填写 |
| GPU 拓扑（PCIe / NVLink / NUMA） | 待填写 |
| CPU / 核数 / RAM / OS | 待填写 |
| GPU 独占情况 / 其他进程 / 温度 | 待填写 |
| Docker / NVIDIA Container Toolkit 版本 | 待填写 |
| 宿主机环境证据（来源 / 相对路径） | 待填写 |

### 1.2 容器

在容器内采集环境日志。可以将同一 Run 的归档目录挂载到容器。

```bash
mkdir -p results/env/server-01
{
  date -Iseconds
  cat /etc/os-release
  python -V
  python -m torch.utils.collect_env
  pip show torch torchvision ultralytics onnxruntime-gpu tensorrt opencv-python fastapi uvicorn
  nsys --version
  ncu --version
  nsys status --environment
  nvidia-smi
} 2>&1 | tee results/env/server-01/container.txt
```

宿主机记录容器镜像与资源限制（不要将含密钥的完整环境变量输出写进报告）：

```bash
mkdir -p results/env/host-01
CONTAINER=your_container
{
  docker inspect --format 'image={{.Image}} memory={{.HostConfig.Memory}} nano_cpus={{.HostConfig.NanoCpus}} cpuset={{.HostConfig.CpusetCpus}}' "$CONTAINER"
  grep RmProfilingAdminOnly /proc/driver/nvidia/params
} 2>&1 | tee "results/env/host-01/${CONTAINER}-runtime.log"
```

| 项目 | 实际配置 |
|---|---|
| 镜像 tag / digest / 容器启动命令（脱敏） | 待填写 |
| Python / CUDA Runtime / PyTorch / cuDNN | 待填写 |
| CUDA_VISIBLE_DEVICES / CPU quota / cpuset / SHM | 待填写 |
| nsys / ncu / GPU 性能计数器权限 | 待填写 |
| 压测客户端配置、位置、网络 / 连接复用 | 待填写 |
| 容器环境证据（来源 / 相对路径） | 待填写 |

> 如遇 ERR_NVGPUCTRPERM，记录 Driver 计数器权限和容器 capability；仅在授权测试环境调整权限，不默认开启 privileged。CPU sampling 不可用时仍可尝试 CUDA trace。未安装工具记 N/A。`nvidia-smi` 显示的 CUDA Version 是驱动支持的版本上限，不等于容器 CUDA Runtime 版本。

### 1.3 模型与服务配置

| 项目 | 实际配置 |
|---|---|
| 项目 / 需求或 Issue / 代码 Git commit | 待填写 |
| 测试目标及预期瓶颈 / 测试边界 | 待填写 |
| SLO 与验收标准（测试前确定） | 待填写 |
| 模型 ID（如 YOLO11n）/ task / 权重 hash | 待填写 |
| Backend（PyTorch / ONNX Runtime / TensorRT）/ 版本 | 待填写 |
| FP32 / FP16 / INT8 / INT8 校准数据 | 待填写 |
| 输入分辨率、静态/动态 Shape、Batch、Layout | 待填写 |
| LetterBox / Normalize / Color Format / NMS / conf / iou / max_det | 待填写 |
| FastAPI / Uvicorn / Worker 数 / 线程池 / 模型实例数 | 待填写 |
| 实际参与推理的 GPU 数 / Worker 与模型实例到 GPU 的绑定 / 请求分发方式 | 待填写 |
| 直接加载模型或 HTTP 代理 / 后端地址（脱敏） | 待填写 |
| API 路径 / Content-Type / 图片或帧数每请求 | 待填写 |
| CUDA Graph / Stream / Dynamic Batch / Queue Delay | 待填写 |
| 负载配置（客户端并发 / 请求量或时长 / 测试数据路径和 hash / 输入分布 / 预热设置） | 待填写 |

## 2. 测试设计与正确性验证

### 2.1 测试边界（分别记录，不能混用）

| 层级 | 起止范围 | 工具 |
|---|---|---|
| 模型层 | GPU 输入已就绪 → Forward 完成；注明是否含 NMS | CUDA Event / trtexec |
| 应用层 | 内存图片 → 检测结果；含前后处理和必要拷贝 | Python Benchmark |
| HTTP 服务层 | 客户端发起请求 → 读取响应完成 | hey |
| 视频全链路（适用时） | 帧采集/解码 → 检测输出，含排队及丢帧 | 视频流压测 |

### 2.2 测试矩阵

- **单卡。** 将推理绑定到一张 GPU。分别建立模型层和服务层基线，记录 Forward、前后处理、排队、端到端延迟和满足 SLO 的吞吐。多个 Worker 共用一张卡时，记录模型实例数及显存占用。
- **整机多卡。** 按生产方式启用整机计划使用的 GPU，通过同一个服务入口施压。每卡独立副本是示例部署，实际记录 GPU 数、每卡实例数、Worker 绑定和请求分发方式。关注整机可用吞吐、端到端尾延迟、逐卡请求或帧数，以及解码、CPU、队列等共享环节。

| Case 前缀 | GPU 范围 / 场景 | Backend / 精度 | 输入尺寸 | Batch | 客户端并发 / 服务端 Workers | 备注 |
|---|---|---|---|---|---|---|
| C01 | 单卡 · 模型基线 | PyTorch FP32 | 640×640 | 1 | N/A | 模型层 |
| C02 | 单卡 · FP16 | PyTorch FP16 | 640×640 | 1 | N/A | 模型层 |
| C03 | 单卡 · Engine 基线 | TensorRT FP16 | 640×640 | 1/2/4/8 | N/A | 模型层，按 Engine Profile |
| C04 | 单卡 · HTTP 基线 | 当前后端 | 640×640 | 1 | 1/2/4/8/16/32/64 / 1 | 固定图片 |
| C05 | 单卡 · Worker 对比 | 当前后端 | 640×640 | 1 | 同 C04 / 2 或 4 | 每 Worker 显存 |
| C06 | 单卡 · Dynamic Batch（可选） | 当前后端 | 640×640 | 1/4/8 | 逐步增加 / 实测配置 | queue delay 0/1/2/5 ms |
| C07 | 单卡、整机多卡分别测 · 真实图片/视频 | 当前后端 | 业务分布 | 实际 | 实际 | 尺寸、目标数、编码分布 |
| C08 | 整机多卡 · HTTP 基线 | 同 C04 | 640×640 | 同 C04 | 逐步增加 / 实际部署 | 同 C04 的固定图片，记录各卡绑定 |

把示例矩阵展开为实际配置，为每个配置分配唯一 Case ID，例如 `C04-1gpu-c8` 和 `C08-4gpu-c8`。比较单卡和整机时，使用相同输入分布、服务入口口径、后端、精度和 SLO。可先在相同总负载下对比，再分别扫描两种部署的 SLO 容量。

在第 1.3 节的负载配置记录原图分辨率/编码/压缩体积、目标数量/密度、测试数据 hash 和缓存条件。固定图片用于可重复压力基线，真实数据集用于最终验收。建议 Warmup 100 次或直到稳定，正式稳态 30–60 秒以上、重复 ≥3 次，冷启动另测。

### 2.3 精度与接口验证

注明基线和当前验证对应的 Case ID / Run ID。原始评估及请求日志按第 9 节引用。验收表引用这里的验证结果。

```bash
# 检测任务示例：使用业务验证集；两种后端使用相同验证配置
mkdir -p results/bench/server-01
MODEL=yolo11n.pt
yolo val model="$MODEL" data=your_val.yaml imgsz=640 batch=1 device=0 \
  2>&1 | tee results/bench/server-01/accuracy.log
```

| 指标 | Baseline | 当前结果 | 允许变化 / SLO | 是否通过 |
|---|---:|---:|---|---|
| mAP50-95 / mAP50（%） | | | | |
| Precision / Recall（%） | | | | |
| API 返回结构 / bbox / class / score | | | | |
| 业务样本正确性（含无目标、密集目标、异常图像） | | | | |

> INT8 校准集应具有代表性，与验证集区分；精度评估与生产 conf 阈值测试分开，保持评估口径一致。

## 3. Baseline 性能测试（不启用 Profiler）

### 3.1 模型层（容器内，可选 TensorRT）

```bash
# 已有 engine；动态 Shape 时追加 --shapes=实际输入名:1x3x640x640
# TensorRT 10.x 示例；11.x 的 CUDA Graph / 数据传输默认行为可能不同
mkdir -p results/bench/server-01
trtexec --loadEngine=yolo11n_fp16.plan --warmUp=1000 --duration=30 \
  --useCudaGraph --noDataTransfers 2>&1 | tee results/bench/server-01/trtexec.log
```

PyTorch 用预先准备的 GPU Tensor + CUDA Event 记录 Forward 耗时，预热后测量并同步 Event；不要将异步 `model(x)` 的 CPU 返回时间误当 GPU 执行时间。`trtexec` GPU Compute Time、Enqueue Time、Throughput 与 HTTP 延迟分开记录，注明 CUDA Graph、传输开关和 Engine 是否包含 NMS。需要对比纯模型和完整 Engine 时使用相同输入 Shape 与配置。

| Case ID / Run ID | GPU Compute P50/P99 (ms) | Enqueue (ms) | Throughput（注明 batch/s 或 img/s） | 传输是否计入 | 证据（来源 / 相对路径） |
|---|---|---|---|---|---|
| 待填写 | | | | | |

### 3.2 HTTP 接口准备（FastAPI + hey）

1. 服务端容器启动（单卡示例，按容器内设备编号和实际入口修改）

```bash
mkdir -p results/env/server-01
CUDA_VISIBLE_DEVICES=0 python -m uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1 \
  2>&1 | tee results/env/server-01/server.log
```

整机多卡按第 1.3 节记录的绑定启动各推理实例，压测统一入口。如果 FastAPI 代理独立后端，在后端设置设备绑定。

2. 客户端校验（multipart 示例：`file` 字段按实际接口修改）

```bash
mkdir -p results/bench/client-01
URL=http://GPU_SERVER:8000/predict
curl --fail-with-body -sS -F 'file=@test.jpg' "$URL" \
  -o results/bench/client-01/api-check.txt
```

3. 生成固定 multipart 请求体（客户端；hey 无 `curl -F` 功能）

```bash
python - <<'PYBODY'
from pathlib import Path
boundary = 'YOLO11BenchmarkBoundary'
image = Path('test.jpg').read_bytes()
header = (f'--{boundary}\r\n'
          'Content-Disposition: form-data; name="file"; filename="test.jpg"\r\n'
          'Content-Type: image/jpeg\r\n\r\n').encode()
Path('body.bin').write_bytes(header + image + f'\r\n--{boundary}--\r\n'.encode())
PYBODY
mkdir -p results/bench/client-01
sha256sum test.jpg body.bin | tee results/bench/client-01/input.sha256
```

使用 raw JPEG 时改成 `-T image/jpeg -D test.jpg`；JSON/Base64 接口改成 `-T application/json -D request.json`。压测前用 curl/测试脚本验证实际响应及业务正确性，hey 不能校验响应内容。

### 3.3 hey 并发扫描（独立客户端优先）

从当前 Run 的归档目录执行，将示例 Run ID 替换为本次分配的编号。扫描时逐个更换并发与 Case ID，每次重复使用新的 Run ID 和归档目录。整机多卡时将 URL 指向实际请求分发入口。

```bash
mkdir -p results/bench/client-01
CASE_ID=C04-1gpu-c8
RUN_ID=20261211-14-01
CONCURRENCY=8
URL=http://GPU_SERVER:8000/predict
CT='multipart/form-data; boundary=YOLO11BenchmarkBoundary'
# Warmup，输出不计入正式结果
hey -z 15s -c 4 -m POST -T "$CT" -D body.bin "$URL" \
  2>&1 | tee results/bench/client-01/warmup.log

# 按业务调整测试时长与 timeout
hey -z 60s -c "$CONCURRENCY" -t 10 -m POST -T "$CT" -D body.bin "$URL" \
  2>&1 | tee "results/bench/client-01/${CASE_ID}_${RUN_ID}.txt"
```

`-c` 为并发 Worker 数，`-z` 为持续时间，`-q` 为每 Worker 的 QPS 限制；hey 是闭环负载，不保证固定到达速率。`-o csv` 可在需要逐请求数据时替换默认 summary 输出，记录为独立测试 Run；CSV 可以按状态码过滤并计算成功请求分位数，但需另外记录实际测试墙钟时长、网络错误和未完成请求。如果需要不同图片轮换、固定到达速率或业务响应校验，改用 Locust/k6 或自定义客户端。

### 3.4 HTTP 测试结果

| Case ID / Run ID | 实际 Batch（若采集） | Total QPS | Success QPS | Avg (ms) | P50 (ms) | P95 (ms) | P99 (ms) | 失败率 (%) | 证据（来源 / 相对路径） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 待填写 | | | | | | | | | |

Success QPS = 成功请求数 / 测试实际墙钟秒数；HTTP 2xx 不必然等于业务成功，需独立验证。单图请求时有效 FPS = 成功 QPS；每请求多图则用实际成功处理图数 / 秒。hey 默认延迟摘要不是专门筛选成功请求的结果；若含错误响应，应标注样本口径并计算成功请求延迟。最大可用吞吐需同时满足 P99、成功率、资源及稳定性 SLO，而非只看峰值 QPS。

每行汇总一个 Run 在客户端看到的整体结果，部署和目标并发查阅该 Case 的配置。整机多卡的分阶段日志或应用指标按 Worker / GPU 标明请求量、有效 FPS（适用时）和排队异常，并用同一 Case ID / Run ID 关联第 4 节的逐卡资源记录。

### 3.5 服务端分阶段埋点

建议用 `time.perf_counter()` / CUDA Event、NVTX、Prometheus Histogram 记录以下阶段。若 FastAPI 只是代理，分别记录 Gateway 与实际 GPU Backend 的 Request ID 和耗时，不能仅测网关；跨机器比较时间戳需同步时钟。不要为生产埋点在每个 GPU 阶段强制全局同步，避免改变执行行为。

| Case ID / Run ID | 阶段 | Mean (ms) | P95 (ms) | P99 (ms) | 计时口径 / 证据（来源 / 相对路径） |
|---|---|---:|---:|---:|---|
| | HTTP / Gateway / 上传解析 | | | | |
| | Image Decode | | | | |
| | Queue Wait（注明线程池/锁/Batch 队列） | | | | |
| | Preprocess | | | | |
| | H2D | | | | |
| | Model Forward | | | | |
| | Postprocess / NMS | | | | |
| | D2H / Result Export | | | | |
| | JSON Serialize / HTTP Response | | | | |

客户端 E2E 引用同一 Run 的第 3.4 节。

Ultralytics `results.speed` 的 preprocess/inference/postprocess 单位是 ms/image；与 Batch wall time、HTTP 请求时延区分。内部阶段可能重叠或嵌套，不将重复范围相加，也不能直接相加各阶段 P99 推算 E2E P99。持续监控额外记录输入/输出 FPS、丢帧率、Queue Depth、Timeout、实际 Batch Size、HTTP 状态码。

## 4. 系统资源监控（与无 Profiler 压测同步）

### 4.1 宿主机轻量监控

1. 按第 9 节的来源标识，从当前 Run 的归档目录采集。压测前启动，结束后 Ctrl+C。

```bash
mkdir -p results/metrics/host-01
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm,clocks.mem --format=csv -l 1 \
  | tee results/metrics/host-01/gpu.csv
```

```bash
nvidia-smi dmon -s pucvmet -d 1 | tee results/metrics/host-01/dmon.log
```

```bash
mkdir -p results/metrics/server-01
docker stats your_container | tee results/metrics/server-01/docker.log
```

```bash
# 替换为实际服务端宿主机 PID；需安装 sysstat
mkdir -p results/metrics/server-01
pidstat -u -r -w -t -p "$SERVER_PID" 1 | tee results/metrics/server-01/cpu.log
```

2. 按第 0 节的稳态时间窗汇总。每个 Run 按 GPU UUID 逐卡记录。

| Case ID / Run ID | GPU UUID | GPU Util avg/max (%) | 显存峰值 (MiB) | 功耗 avg/max (W) | 温度 max (°C) | SM 时钟 | 证据（来源 / 相对路径） |
|---|---|---:|---:|---|---:|---|---|
| 待填写 | | | | | | | |

CPU avg (%) 和 RAM 峰值按整机、容器或进程各记一次，同时填写采集对象、单位和证据（来源 / 相对路径）。

> GPU Util 是采样窗口内 GPU 忙碌比例，不代表 SM 或 Tensor Core 峰值算力利用率；`utilization.memory` 不是显存容量占比，也不是精确带宽利用率。低于采样周期的短 Kernel 用 nsys 分析。记录降频、其他进程、XID、OOM 等干扰；CPU 百分比注明归一化口径。

### 4.2 持续监控（可选）

DCGM Exporter + Node Exporter / cAdvisor + 应用 Metrics → Prometheus → Grafana。使用第 0 节的稳态时间窗，记录采集间隔、数据源、Dashboard 链接和告警阈值，将相关导出数据及异常截图按来源归档。深度 Profiling 时如硬件计数器冲突，应在获准后暂停 DCGM profiling 指标采集并在结束后恢复；不必停止普通监控。

| 指标 | 采集工具 / 实际指标名 | 观测结果 / 异常及证据（来源 / 相对路径） |
|---|---|---|
| GPU Util / SM Active / DRAM Active / Tensor Pipe（支持时） | DCGM | |
| 显存、功耗、时钟、温度、XID | DCGM | |
| CPU / RSS / 网络 / 容器资源 | Node Exporter / cAdvisor | |
| HTTP QPS / P99 / 状态码 / 阶段耗时 / Queue Depth / FPS / Drop Rate | 应用 Metrics（自定义） | |

## 5. Nsight Systems（系统级分析）

### 5.1 采集信息

在第 0 节关联基线 Case ID 和 Run ID。

| 项目 | 记录 |
|---|---|
| 采集目标（CPU、CUDA、通信、调度等） | 待填写 |
| 目标进程 / PID / GPU / 子进程覆盖情况 | 待填写 |
| 预热状态 / Trace 类别 / 实际采集起止（与第 0 节稳态窗分别记录） | 待填写 |
| 采集权限 / GPU Metrics / CPU sampling 状态 | 待填写 |

> 在实际执行 CUDA 的容器/进程内启动 nsys，不要只 profile 压测客户端或纯 HTTP 网关。先执行无 Profiler 基线，再单独复现相同负载。以下是示例启动命令，按 `nsys profile --help` 和实际版本检查参数。

#### Python NVTX 埋点

两个 CUDA 版本的 `devel` 镜像均声明了 `nvtx` 依赖。若服务使用独立 Python 环境，请在该环境安装 `nvtx`。

在 GPU 后端的同步处理函数中标记各阶段。以下函数名代表业务代码，按实际接口替换。若队列由当前线程消费，可在取任务的阻塞调用外单独标记 `queue_wait`，它表示 Worker 等待任务的时间。不要让同一个范围跨线程或跨 `await`。

```python
import nvtx

def infer(image_bytes):
    with nvtx.annotate("decode", domain="cv"):
        image = decode(image_bytes)
    with nvtx.annotate("preprocess", domain="cv"):
        inputs = preprocess(image)
    with nvtx.annotate("predict", domain="cv"):
        outputs = predict(inputs)
    with nvtx.annotate("postprocess", domain="cv"):
        return postprocess(outputs)
```

若直接调用封装了预处理和后处理的 YOLO `model.predict()`，可先标记整个调用为 `predict`。需要拆分时，在 Predictor 内部的对应步骤加标记，避免重复执行预处理或后处理。

第 5.2 节的命令已启用 NVTX 采集。在 Nsight Systems 时间线上，沿范围内的 CUDA API 调用查看关联的 GPU Kernel。CUDA 异步执行时，CPU 上的范围宽度不能直接当作 GPU 耗时，无需为埋点添加全局同步。

### 5.2 采集命令（容器内服务端 + hey 客户端）

1. 服务端（单 Worker 示例，按选定 Case 恢复实际启动配置，并按模型加载时间调整 delay）

```bash
mkdir -p results/profiles/server-01
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --delay=30 --duration=10 --kill=none \
  -o results/profiles/server-01/server \
  python -m uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

2. 客户端：服务 Ready 并预热后执行（并发改成目标 Case，保证负载覆盖整个采集窗口）。

```bash
mkdir -p results/bench/client-01
hey -z 60s -c 16 -t 10 -m POST \
  -T 'multipart/form-data; boundary=YOLO11BenchmarkBoundary' -D body.bin \
  http://GPU_SERVER:8000/predict 2>&1 | tee results/bench/client-01/nsys-load.log
```

若启动时间超过 delay，增大 delay 后重试。FastAPI 若只是代理，改为 profile 后端推理进程。使用多 Worker 时核实目标进程树是否被采集。

将实际执行命令保存到 `scripts/`，在第 0 节引用。报告和客户端日志按来源归档。

### 5.3 统计与 Timeline

在采集所用的容器中运行以下 Bash 命令。CUDA 11 镜像中的 Nsight Systems 2022.4 使用旧报告名。命令按当前 `nsys` 支持的名称选择报告，两个版本都统计 CUDA Kernel、CUDA API 和 GPU 内存操作耗时。

```bash
REPORT=results/profiles/server-01/server.nsys-rep
(
  set -eo pipefail
  reports=$(nsys stats --help-reports 2>&1)
  report_name() {
    if [[ $reports != *"$1"* && $reports == *"$2"* ]]; then
      echo "$2"
    else
      echo "$1"
    fi
  }
  kernels=$(report_name cuda_gpu_kern_sum gpukernsum)
  apis=$(report_name cuda_api_sum cudaapisum)
  memory=$(report_name cuda_gpu_mem_time_sum gpumemtimesum)
  nsys stats --report "$kernels,$apis,$memory" "$REPORT" \
    | tee results/profiles/server-01/nsys_stats.txt
)
# 可选：导出 SQLite 供进一步分析
# nsys export --type=sqlite "$REPORT"
```

在下表引用报告、统计文件或截图的来源与相对路径，并注明证据所对应的 Trace 片段、GPU、Stream 和 NVTX 范围。

| Top Kernel / API（实际名称） | Calls | Total (ms) | Avg (µs) | 同类总耗时占比 (%) | 对应算子 / NVTX | 是否进入 ncu |
|---|---:|---:|---:|---:|---|---|
| 待填写 | | | | | | |

> Kernel 汇总时间可能包含不同 Stream/设备的重叠执行，不直接等于端到端 wall time；占比需注明分母（例如全部 Kernel duration 之和）。

| 排查项 | 证据（来源 / 相对路径 / Trace 片段） | 初步结论 |
|---|---|---|
| GPU Idle / Kernel 间空洞 | | |
| CUDA API / Launch / 同步阻塞 | | |
| H2D / D2H / Memcpy 与计算重叠 | | |
| CPU 线程、调度和队列等待 | | |
| Decode / Resize / NMS / JSON 序列化 / Worker 竞争 | | |

## 6. Nsight Compute（仅在发现 Kernel 瓶颈时）

### 6.1 目标 Kernel 与复现

| 项目 | 记录 |
|---|---|
| 来源 Case ID / nsys Run ID / 报告来源及相对路径 / Kernel 原名 | 待填写 |
| 算子 / 输入 Shape / Stride / Dtype / Batch | 待填写 |
| GPU / Stream / Grid / Block / 调用位置 | 待填写 |
| Microbenchmark 路径 / 实际启动命令 | 待填写 |
| Replay 模式 / Cache / Clock 控制 | 待填写 |

先用 nsys 取得 Kernel 名称，准备 `kernel_benchmark.py` 复现真实 Shape。基础和详细采集分别使用各自的 Run ID，在对应目录执行准备命令和本次选用的采集命令。

```bash
mkdir -p results/profiles/server-01
# 改成从 nsys 取得的真实名称正则；检查实际匹配结果
KERNEL_REGEX='.*YOUR_KERNEL.*'
ncu --target-processes all --set basic \
  --kernel-name "regex:${KERNEL_REGEX}" --launch-skip 0 --launch-count 1 \
  -o results/profiles/server-01/kernel_basic python kernel_benchmark.py

ncu --target-processes all \
  --kernel-name "regex:${KERNEL_REGEX}" --launch-skip 0 --launch-count 1 \
  --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --section Occupancy --section WarpStateStats \
  -o results/profiles/server-01/kernel_detail python kernel_benchmark.py
```

> 通过 `ncu --list-sections` 核对 Section；按实际 warmup 和调用位置调整 launch-skip，或在脚本中使用 cudaProfilerStart/Stop 并传入 `--profile-from-start off`。CUDA Graph、通信 Kernel 或多进程工作负载需确认支持的 replay 模式，不盲目采集整个服务。ncu 与 nsys 不同时附加同一工作负载；ncu 可能改变执行顺序、Cache、时钟和耗时，其结果不用于业务延迟验收。

在下表引用归档后的 `.ncu-rep` 或截图，附来源标识和相对路径。

### 6.2 核心指标及判断

| 指标 | 数值 / 单位 | 证据（来源 / 相对路径）及判断 |
|---|---|---|
| Kernel Duration / Grid / Block | | |
| SM / DRAM Throughput（% peak，注明口径） | | |
| Tensor Pipe / Roofline（适用时） | | |
| Achieved / Theoretical Occupancy | | |
| Registers / Shared Memory / Local Memory | | |
| L1 / L2 Hit Rate / Memory Transactions | | |
| Warp Stall / Eligible Warps / Issue Active | | |
| 最可能瓶颈（计算 / 带宽 / 延迟 / 并行度等） | | |

结论：待填写。不要凭单个计数器判定 Compute Bound / Memory Bound；结合 Roofline、访存模式、并行度和 Timeline 验证。

## 7. 瓶颈分析与优化记录

| ID | 现象 | 来源 Case ID / Run ID / 证据来源及相对路径 | 瓶颈假设 | 优化措施 | 优先级 | 实验 Case ID / Run ID / 结论 |
|---|---|---|---|---|---|---|
| OPT-01 | | | | | | |

每次尽量只修改一个变量；记录代码 commit、参数 diff、资源和正确性变化。失败实验也要保留，避免重复尝试。

## 8. 性能回归与验收

在相同 GPU、模型、输入分布、并发、精度验证数据及监控条件下重新运行第 3、4 节，不启用 nsys/ncu。每组建议至少 3 次，报告重复间波动；不要平均各 Run 的 P99 当作合并样本 P99。

按单卡、整机多卡分别汇总验收。每张结果表注明部署、测试边界、基线和优化后的 Case ID 及纳入汇总的 Run ID。若比较扩展收益，列出两种部署各自满足同一 SLO 的最大 Success QPS 或有效 FPS，以及对应 Run ID。

| 指标 | 单位 | Baseline | Optimized | 改善率 (%) | 验收阈值 | Pass / Fail |
|---|---|---:|---:|---:|---|---|
| Success QPS | req/s | | | | | |
| 有效 FPS | img/s | | | | | |
| P99 HTTP E2E | ms | | | | | |
| GPU Forward | ms | | | | | |
| Queue Wait P99 | ms | | | | | |
| 显存峰值 | MiB | | | | | |
| CPU 使用率 | % | | | | | |
| 失败率 | % | | | | | |
| mAP50-95 | % | | | | | |
| 丢帧率 | % | | | | | |

改善率：越高越好 `(new - base) / base × 100%`；越低越好 `(base - new) / base × 100%`；基线为 0 时报告绝对差。精度/错误率优先报告百分点差（pp），而非相对改善率。阈值由实际业务 SLO 和测试方差决定。

## 9. 结论及归档

| 项目 | 记录 |
|---|---|
| 最优配置 / 最大满足 SLO 的负载 | 待填写 |
| 关键瓶颈及证据 | 待填写 |
| 优化收益 / 精度影响 / 资源成本 | 待填写 |
| 未解决问题 / 限制 / 后续计划 | 待填写 |
| 是否通过 / 审核人 | 待填写 |

把客户端、宿主机、容器和各实例的原始文件归到对应 Run 目录，保持 `results/<类别>/<来源标识>/<文件名>` 结构。可使用共享挂载，也可先在采集端保存再汇集。单实例示例使用 `client-01`、`host-01` 和 `server-01`。有多个采集端时按实际主机、实例或 Rank 分配唯一的来源标识，保留与第 1 节部署配置的对应关系，分别保存同名文件。

证据引用写成「来源标识 + 相对于该 Run 目录的路径」。引用其他 Run 的证据时，在引用中加上其 Run ID。例如汇总中可引用 Case `C04-1gpu-c8` 的压测日志 `20261211-14-01 · client-01 · results/bench/client-01/C04-1gpu-c8_20261211-14-01.txt`。

```text
20261211-14-01/
├── profiling.md               # 当前 Run 记录，含配置来源 Run ID
├── results/
│   ├── env/
│   │   ├── host-01/            # 宿主机环境、容器资源配置
│   │   └── server-01/          # 容器环境和服务日志
│   ├── bench/
│   │   ├── client-01/          # 客户端压测、接口校验
│   │   └── server-01/          # 服务端评估、模型层结果（适用时）
│   ├── metrics/
│   │   ├── host-01/            # 宿主机及逐卡资源
│   │   └── server-01/          # 服务实例的容器和进程采样
│   └── profiles/
│       └── server-01/          # 按实例或 Rank 分目录保存报告及截图
└── scripts/                   # 本次执行的脚本与配置变更
```

归档检查：

- [ ] 每个 Case 都记录测试边界、单卡或整机多卡、实际部署和输入数据版本。
- [ ] 每个 Run 的第 0 节包含配置来源、命令路径和稳态时间窗。各证据的来源标识和相对路径可在对应 Run 目录内解析。
- [ ] 优化前后对比使用相同测试口径，并完成正确性验证。
- [ ] 所有敏感请求内容、Token、密钥和内部地址按规定脱敏。

## 10. 参考文档

- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/)
- [Nsight Systems Analysis Guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)
- [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- [DCGM Exporter](https://github.com/NVIDIA/dcgm-exporter)
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [TensorRT 10.x Benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html)
- [hey 使用说明](https://github.com/rakyll/hey)
