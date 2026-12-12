#!/usr/bin/env bash
# Usage:
#   bash run.sh quick [GPU list]   quick look only (~3 % of the work), exits when done
#   bash run.sh full  [GPU list]   everything; jobs already finished (e.g. by "quick") are skipped
# GPU list default: 0,1,2,3,4,5,6,7. Run inside the already-activated conda env (numpy + torch with CUDA).
set -e
cd "$(dirname "$0")"
MODE=${1:-quick}
GPUS=${2:-0,1,2,3,4,5,6,7}
case "$MODE" in quick) EXTRA="--quick" ;; full) EXTRA="" ;; *) echo "mode must be quick or full"; exit 1 ;; esac
IFS=',' read -ra LIST <<< "$GPUS"
N=${#LIST[@]}
python - "$GPUS" <<'PY'
import sys, torch
ids = [int(x) for x in sys.argv[1].split(",")]
assert torch.cuda.is_available(), "torch has no CUDA"
for i in ids:
    torch.arange(10, device=f"cuda:{i}").sort(stable=True).values.sum().item()   # fails here if this torch build lacks the GPU arch
    print(f"cuda:{i} {torch.cuda.get_device_name(i)} cc={torch.cuda.get_device_capability(i)} free={torch.cuda.mem_get_info(i)[0]/2**30:.0f} GiB  ok")
print("torch", torch.__version__)
PY
mkdir -p results_gpu_ds logs
for s in "${!LIST[@]}"; do
  g=${LIST[$s]}
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    nohup nice -n 19 python gpu_ds_overnight.py --fronts certified_fronts.json --out results_gpu_ds \
      --device cuda:0 --shard $s --nshards $N $EXTRA > logs/${MODE}_shard$s.log 2>&1 &
  echo "[$MODE] shard $s/$N -> GPU $g  (PID $!, log logs/${MODE}_shard$s.log)"
done
echo "progress: tail -n 1 logs/${MODE}_shard*.log    when every log ends with 'done': python summarize.py"
