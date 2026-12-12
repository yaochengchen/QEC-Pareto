#!/usr/bin/env bash
# Overnight sensitivity runs, sequential, low priority. Usage: ./run_night.sh [workers]  (default 180)
set -euo pipefail
cd "$(dirname "$0")"
WORKERS=${1:-180}
mkdir -p logs
nohup bash -c "
for P in night_A_n40_80k night_B_lambda03 night_B_lambda30 night_C_p0001 night_C_p003; do
  nice -n 19 python scripts/run_grid.py configs/\$P.yaml --workers $WORKERS || exit 1
done
" > logs/night_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "started PID $!: 180 + 180 + 180 + 180 + 180 = 900 runs; follow with: tail -f logs/night_*.log"
