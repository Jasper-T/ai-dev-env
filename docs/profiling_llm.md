# NVIDIA Profiling — LLM 推理服务（vLLM）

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
  pip show vllm torch triton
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

### 1.3 模型与推理服务配置

| 项目 | 实际配置 |
|---|---|
| 项目 / 需求或 Issue / 代码 Git commit | 待填写 |
| 测试目标及预期瓶颈 / 测试边界 | 待填写 |
| SLO 与验收标准（测试前确定） | 待填写 |
| 模型 ID / revision / 权重版本 / Tokenizer | 待填写 |
| vLLM / Triton / Attention Backend | 待填写 |
| Dtype / Quantization / KV Cache Dtype | 待填写 |
| TP / PP / DP / EP（适用时） | 待填写 |
| 实际 GPU 总数 / 每实例 GPU 数 / 副本数 / Rank 或 Worker 到 GPU 的映射 / 请求路由 | 待填写 |
| max_model_len / max_num_seqs / max_num_batched_tokens | 待填写 |
| gpu_memory_utilization / KV Cache 容量 | 待填写 |
| Chunked Prefill / Prefix Cache / CUDA Graph / Speculative Decode | 待填写 |
| Sampling 参数 / EOS / Streaming / API Endpoint | 待填写 |
| 负载配置（目标并发和到达速率 / 请求量 / 目标输入输出分布 / 数据路径和 hash / 随机种子 / 预热设置） | 待填写 |

## 2. 测试设计与正确性验证

### 2.1 部署场景与 Workload 矩阵

先用目标权重、精度、上下文长度和代表性并发验证显存与 KV Cache 容量，再选择适用的部署场景。

- **单卡实例。** 单卡可运行目标配置时记录单卡基准，覆盖代表性上下文和负载。若目标配置无法单卡运行，记录限制与证据，以满足该配置的最少 GPU 数建立基准。
- **一个实例跨多卡。** 生产使用 TP、PP 或其他跨卡并行时，按实际配置测量。额外关注各卡显存与忙闲差异、跨卡通信以及通信与计算重叠。
- **多副本服务。** 生产向多个副本分发请求时，经实际路由入口测量整体 Goodput 与尾延迟，同时记录每副本请求量、队列、KV Cache 和负载不均。副本本身也跨卡时，同时记录副本内并行和副本间路由。

| 负载前缀 | 负载场景 | Input Tokens | Output Tokens | 并发上限 | 到达速率 (req/s) | 请求数 | 备注 |
|---|---|---:|---:|---|---|---|---|
| L01 | 单请求延迟 | 512 | 128 | 1 | inf | 适量 | 低并发 |
| L02 | 常规对话 | 2048 | 512 | 1/2/4/8/16/32/64 | inf | 待定 | 饱和吞吐扫描 |
| L03 | Prefill 压力 | 8192 | 128 | 1/8/32 | inf | 待定 | 受上下文限制 |
| L04 | Decode 压力 | 128 | 2048 | 1/8/32 | inf | 待定 | 长输出 |
| L05 | 长上下文 | 16384 | 1024 | 1/4/8 | inf | 待定 | 按模型能力调整 |
| L06 | 实际业务混合流量 | 真实分布 | 真实分布 | 待定 | 逐步提升 | 待定 | SLO 容量测试 |

将实际部署与适用的负载组合，为每个具体配置分配唯一 Case ID。例如 `L02-1gpu-c8`、`L02-tp2-c8`、`L02-r2-c8` 分别表示一个单卡实例、一个 TP=2 的实例及两个单卡副本，客户端总并发均为 8。以第 1.3 节记录的实际参数为准。

在第 1.3 节记录目标流量分布等负载配置。每次 Run 的实际 ISL/OSL 分布见第 3.3 节，prefix cache 命中率、客户端排队和服务端排队引用本次采集的证据。固定请求数不保证测试时长足够；建议稳态至少 30–60 秒或按请求规模延长，重复 ≥3 次。

### 2.2 正确性与质量门槛

注明基线和当前验证对应的 Case ID / Run ID。原始评估及请求日志按第 9 节引用。验收表引用这里的验证结果。

| 检查项 | 验证方式 / 数据集 | 基线 | 当前结果 | 是否通过 |
|---|---|---|---|---|
| API / Streaming 响应、finish reason | 固定测试请求 | | | |
| 输出有效性 / 实际 token 长度 | 请求级结果 | | | |
| 质量指标（任务准确率、评测分数等） | 业务评测集 | | | |
| 量化或精度变更后的质量下降 | 同一评测集 | | | |

## 3. Baseline 性能测试（不启用 Profiler）

### 3.1 启动推理服务（容器内）

1. 运行（单卡实例示例，替换模型路径；跨卡实例或多副本按选定 Case 的配置启动）

```bash
mkdir -p results/env/server-01
MODEL=/models/your_model
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" --host 0.0.0.0 --port 8000 \
  2>&1 | tee results/env/server-01/server.log
```

实际执行命令保存至 `scripts/`。启动日志按第 9 节引用，需要分析启动耗时时记录 Ready 时间。

### 3.2 在线 Benchmark（独立客户端优先）

按选定部署和负载设置 Case ID，将示例 Run ID 替换为本次分配的编号，并从当前 Run 的归档目录执行。测量多副本整体性能时，BASE_URL 指向实际路由入口。

```bash
mkdir -p results/bench/client-01
CASE_ID=L02-1gpu-c8
RUN_ID=20261211-14-02
BASE_URL=http://GPU_SERVER:8000
MODEL=/models/your_model  # 客户端须可访问对应 tokenizer；别名用 --served-model-name
# 先用代表性负载预热；不将 Warmup 计入正式结果
vllm bench serve --backend vllm --base-url "$BASE_URL" --model "$MODEL" \
  --dataset-name random --random-input-len 2048 --random-output-len 512 \
  --num-prompts 32 --max-concurrency 8 --request-rate inf \
  2>&1 | tee results/bench/client-01/warmup.log

# 正式压测（一个 Case 的一次运行）
vllm bench serve --backend vllm --base-url "$BASE_URL" --model "$MODEL" \
  --dataset-name random --random-input-len 2048 --random-output-len 512 \
  --random-range-ratio 0 --num-prompts 1000 --seed 42 --ignore-eos \
  --max-concurrency 8 --request-rate inf \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --save-result --result-dir results/bench/client-01 --result-filename "${CASE_ID}_${RUN_ID}.json" \
  2>&1 | tee "results/bench/client-01/${CASE_ID}_${RUN_ID}.log"
```

`inf` 表示尽快提交请求，配合并发上限用于容量扫描；固定到达速率测试将 `--request-rate` 改为目标 req/s，并记录实际到达及客户端限制。`--ignore-eos` 仅用于控制合成负载的输出长度；真实业务通常遵循 EOS。API、tokenizer、参数名以实际 vLLM 版本及 `vllm bench serve --help` 为准。需要 Goodput 时添加实际 SLO，如 `--goodput ttft:500 tpot:50`（仅示例，单位 ms）。

### 3.3 性能记录

| Case ID / Run ID | 实际 req/s | 成功 / 总数 | 输入 tok/s | 输出 tok/s | 总 tok/s | Goodput (req/s) | JSON 和日志证据（来源 / 相对路径） |
|---|---:|---|---:|---:|---:|---:|---|
| 待填写 | | | | | | | |

| Case ID / Run ID | TTFT P50/P95/P99 (ms) | TPOT P50/P95/P99 (ms) | ITL P50/P95/P99 (ms) | E2E P50/P95/P99 (ms) | 实际 ISL/OSL |
|---|---|---|---|---|---|
| 待填写 | | | | | |

指标口径：TTFT 为请求至首 Token；TPOT 为单请求首 Token 后平均每 Token 时间（多于一个输出 Token 时）；ITL 为相邻 Token 到达间隔（工具观测粒度可能受 streaming chunk 影响）；E2E 为请求至响应完成。Goodput 为满足全部指定 SLO 的成功请求数/秒，区别于总吞吐。注明客户端计时起点和是否包含客户端排队。

两张表用同一 Case ID / Run ID 对齐客户端整体结果，共用吞吐表的原始证据和第 0 节的稳态时间窗。单实例或逐副本数据的来源标识应对应具体实例。跨部署比较时固定模型、精度、输入输出分布及 SLO，分别报告同一负载下的延迟和各部署满足 SLO 的容量。

离线推理（可选）：用 `vllm bench latency` / `vllm bench throughput` 记录固定 Batch 的模型性能，用作诊断，不直接与在线 API 延迟比较。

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

2. 按第 0 节的稳态时间窗汇总。每个 Run 按 GPU UUID 逐卡记录，按第 1.3 节的映射定位实例或 Rank。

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
| TTFT / TPOT / ITL / 请求队列 / KV Cache / token 吞吐 | vLLM `/metrics`（按版本核对实际名称） | |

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

在实际提交 CUDA 工作的 vLLM Worker 中包住一次模型执行。以下是包装函数示例，`execute` 是原有的同步执行函数，两个标志由当前调度批次的实际工作决定。启用分块预填充时，同一步可能同时处理 prompt 和生成中的 token。

```python
import nvtx

def run_step(execute, batch, *, has_prefill, has_decode):
    if has_prefill and has_decode:
        phase = "mixed"
    elif has_prefill:
        phase = "prefill"
    elif has_decode:
        phase = "decode"
    else:
        phase = "other"

    with nvtx.annotate(phase, domain="llm"):
        return execute(batch)
```

需在 Worker 的调用点接入该包装函数。若无法可靠区分阶段，统一用 `model_step` 标记原调用。一个范围可能覆盖多个请求，单请求 TTFT 和 ITL 仍以客户端测量为准。

第 5.2 节的命令已启用 NVTX 采集。在 Nsight Systems 时间线上，沿范围内的 CUDA API 调用查看关联的 GPU Kernel。CUDA 异步执行时，CPU 上的范围宽度不能直接当作 GPU 耗时，无需为埋点添加全局同步。

### 5.2 采集命令（容器内服务端 + 独立压测客户端）

1. 服务端（按选定 Case 恢复实际启动配置，并按实测模型 Ready 时间调整 delay）

```bash
mkdir -p results/profiles/server-01
MODEL=/models/your_model
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --trace-fork-before-exec=true --cuda-graph-trace=node \
  --delay=60 --duration=10 --kill=none \
  -o results/profiles/server-01/server \
  vllm serve "$MODEL" --host 0.0.0.0 --port 8000
```

2. 客户端：先确认服务 Ready、完成预热，再按第 3.2 节运行目标 Case，使稳态负载覆盖整个采集窗口；如模型启动或预热过慢，增大 delay 并重新采集。多进程/多 GPU 确认实际 Worker CUDA trace 均存在。需要更精确控制时，可按当前 vLLM 官方 Profiling 文档使用 CUDA profiler API 与 `vllm bench serve --profile`；服务端须配置匹配的 profiler，不能只增加客户端参数。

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
| Prefill / Decode、NCCL、通信计算 Overlap、GPU 间负载差异 | | |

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

在相同模型、输入分布、并发、精度验证数据及监控条件下重新运行第 3、4 节，不启用 nsys/ncu。固定计划比较变量以外的硬件与部署条件。每组建议至少 3 次，报告重复间波动；不要平均各 Run 的 P99 当作合并样本 P99。

按目标部署场景汇总验收。每张结果表注明部署、基线和优化后的 Case ID 及纳入汇总的 Run ID。若优化本身是改变并行配置或副本数，列明 GPU 数、并行配置及请求路由的变化，并使用相同的负载、质量与 SLO 口径比较。

| 指标 | 单位 | Baseline | Optimized | 改善率 (%) | 验收阈值 | Pass / Fail |
|---|---|---:|---:|---:|---|---|
| 成功请求吞吐 | req/s | | | | | |
| 输出 Token 吞吐 | tok/s | | | | | |
| Goodput | req/s | | | | | |
| P99 TTFT | ms | | | | | |
| P99 TPOT | ms | | | | | |
| P99 ITL | ms | | | | | |
| P99 E2E | ms | | | | | |
| 每卡显存峰值 | MiB | | | | | |
| 错误率 | % | | | | | |
| 质量评测分数 | 按评测定义 | | | | | |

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

证据引用写成「来源标识 + 相对于该 Run 目录的路径」。引用其他 Run 的证据时，在引用中加上其 Run ID。例如汇总中可引用 Case `L02-1gpu-c8` 的原始压测结果 `20261211-14-02 · client-01 · results/bench/client-01/L02-1gpu-c8_20261211-14-02.json`。同一次压测的控制台日志使用同名 `.log` 文件。

```text
20261211-14-02/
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

- [ ] 每个 Case 都记录所选部署场景、并行配置、实例或副本数和输入数据版本。
- [ ] 每个 Run 的第 0 节包含配置来源、命令路径和稳态时间窗。各证据的来源标识和相对路径可在对应 Run 目录内解析。
- [ ] 优化前后对比使用相同测试口径，并完成正确性验证。
- [ ] 所有敏感请求内容、Token、密钥和内部地址按规定脱敏。

## 10. 参考文档

- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/)
- [Nsight Systems Analysis Guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)
- [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- [DCGM Exporter](https://github.com/NVIDIA/dcgm-exporter)
- [vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)
- [vLLM Profiling](https://docs.vllm.ai/en/latest/contributing/profiling/)
- [vLLM bench serve](https://docs.vllm.ai/en/stable/cli/bench/serve/)
