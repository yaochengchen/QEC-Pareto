#!/usr/bin/env bash
# Frozen main run (phase B). Low priority. Usage: ./run_main.sh [workers]   (default 48)
set -euo pipefail
cd "$(dirname "$0")"
WORKERS=${1:-48}
mkdir -p logs
nohup nice -n 19 python scripts/run_grid.py configs/signal_ablation_protocol.yaml --workers "$WORKERS" \
  > logs/main_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "started PID $! with $WORKERS workers; follow with: tail -f logs/main_*.log  (1200 runs, ~440 CPU-h)"
