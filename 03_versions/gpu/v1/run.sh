#!/usr/bin/env bash
# Usage: bash run.sh [gpu_id]   (default 0). Run inside your already-activated conda env (needs numpy + torch with CUDA).
GPU=${1:-0}
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup nice -n 19 python gpu_ds_overnight.py --fronts certified_fronts.json --out results_gpu_ds --device cuda:0 > run.log 2>&1 &
echo "started PID $! on GPU $GPU; follow with: tail -f run.log"
