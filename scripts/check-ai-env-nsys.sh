#!/usr/bin/env bash
set -euo pipefail
CUDA="${CUDA:-12}"
case "$CUDA" in
    11|12) image="${IMAGE:-ai-env:cu$CUDA-devel}" ;;
    *) printf 'Invalid CUDA %s. Use 11 or 12.\n' "$CUDA" >&2; exit 1 ;;
esac
echo "Image: $image"
out=$(mktemp -d "$PWD/nsys-check.XXXXXXXX")
echo "Results: $out"
docker run --pull=never --rm -i --gpus "device=${GPU:-0}" -v "$out:/check" -w /check "$image" bash -s 2>&1 <<'CONTAINER' | tee "$out/run.log"
set -euo pipefail
nvidia-smi -L
type -a nsys
dpkg -l | grep -E "nsight|libdw" || true
python -c 'import ctypes; ctypes.CDLL("libdw.so.1")'
readlink -f "$(command -v nsys)"
nsys --version
cat > probe.cu <<'CUDA'
#include <cuda_runtime.h>
#include <cstdio>
#include <nvtx3/nvToolsExt.h>
#define CHECK(call) do { auto e=(call); if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); return 1;} } while(0)
__global__ void probe_add(int *p) { p[blockIdx.x*blockDim.x+threadIdx.x]++; }
int main(){
    static int host[65536];
    int *p;
    CHECK(cudaMalloc(&p,sizeof(host)));
    nvtxRangePushA("probe");
    CHECK(cudaMemcpy(p,host,sizeof(host),cudaMemcpyHostToDevice));
    for(int i=0;i<100;i++) probe_add<<<256,256>>>(p);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(host,p,sizeof(host),cudaMemcpyDeviceToHost));
    nvtxRangePop();
    CHECK(cudaFree(p));
    if(host[0]!=100) return 1;
    puts("CUDA OK");
}
CUDA
nvcc -arch=native probe.cu -o probe -ldl
./probe
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none -o trace ./probe
test -s trace.nsys-rep
failed=0
if nsys export --type=sqlite -o explicit.sqlite trace.nsys-rep && [[ $(head -c 15 explicit.sqlite) == 'SQLite format 3' ]]; then
    echo 'export OK'
else
    echo 'export FAILED'
    failed=1
fi
reports=$(nsys stats --help-reports 2>&1)
for report in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum; do
    case "$report" in
        cuda_gpu_kern_sum) legacy=gpukernsum; pattern=probe_add ;;
        cuda_api_sum) legacy=cudaapisum; pattern=cudaMemcpy ;;
        cuda_gpu_mem_time_sum) legacy=gpumemtimesum; pattern='memcpy|HtoD|DtoH' ;;
    esac
    # Nsight Systems 2022.4 uses older report names. Keep CSV filenames stable.
    name=$report
    if [[ $reports != *"$report"* && $reports == *"$legacy"* ]]; then
        name=$legacy
    fi
    if nsys stats --force-export=true --report "$name" --format csv trace.nsys-rep | tee "$report.csv" && grep -Ei '^[[:space:]"]*[0-9].*,.*('"$pattern"')' "$report.csv" >/dev/null; then
        echo "$report OK"
    else
        echo "$report FAILED"
        failed=1
    fi
done
exit "$failed"
CONTAINER
docker run --rm -i -v "$out:/check:ro" "$image" python3 - /check/explicit.sqlite <<'PY'
import sqlite3, sys
with sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True) as db:
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_MEMCPY", "NVTX_EVENTS"):
        count = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(table, count)
        if not count:
            raise SystemExit(f"Empty table: {table}")
PY
echo "PASS: profile, stats, export"
