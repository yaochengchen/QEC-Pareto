#!/usr/bin/env bash
# Phase A tuning grid. Low priority (nice 19) so GPU jobs and other users are not affected.
# Usage: ./run_phaseA.sh [workers]   (default 48 = half the physical cores)
set -euo pipefail
cd "$(dirname "$0")"
# uses whatever `python` is active (your conda env); no venv activation
WORKERS=${1:-48}
mkdir -p logs
nohup nice -n 19 python scripts/run_grid.py configs/week2_phaseA.yaml --workers "$WORKERS" \
  > logs/phaseA_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "started PID $! with $WORKERS workers; follow with: tail -f logs/phaseA_*.log"
