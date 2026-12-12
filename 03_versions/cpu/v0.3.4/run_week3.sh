#!/usr/bin/env bash
# Week-3 sensitivity runs, sequential, low priority. Usage: ./run_week3.sh [workers]
set -euo pipefail
cd "$(dirname "$0")"
WORKERS=${1:-48}
mkdir -p logs
nohup bash -c "
nice -n 19 python scripts/run_grid.py configs/week3_lambda03.yaml --workers $WORKERS &&
nice -n 19 python scripts/run_grid.py configs/week3_lambda3.yaml --workers $WORKERS &&
nice -n 19 python scripts/run_grid.py configs/week3_longbudget.yaml --workers $WORKERS
" > logs/week3_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "started PID $!; 60 + 60 + 40 runs; follow with: tail -f logs/week3_*.log"
