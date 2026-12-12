#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
FILES=""
for P in night_A_n40_80k night_B_lambda03 night_B_lambda30 night_C_p0001 night_C_p003; do
  echo "== summarising $P"; nice -n 19 python scripts/summarize_grid.py results/$P | tail -1
  FILES="$FILES results/$P/summary.json results/$P/summary.md results/$P/hv_curves.png results/$P/protocol_used.yaml"
done
echo "== certifying night_A"; nice -n 19 python scripts/certify_fronts.py results/night_A_n40_80k --W 6 --workers 48
FILES="$FILES results/night_A_n40_80k/certified_fronts.json results/night_A_n40_80k/certified_fronts.md"
NAME=night_return_$(date +%Y%m%d_%H%M%S).tgz
tar czf "$NAME" $FILES
echo "send back: $PWD/$NAME ($(du -h "$NAME" | cut -f1))"
