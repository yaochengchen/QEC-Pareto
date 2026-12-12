#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for d in results/week3_lambda03 results/week3_lambda3 results/week3_longbudget; do
  nice -n 19 python scripts/summarize_grid.py "$d" > /dev/null
done
NAME=week3_return_$(date +%Y%m%d_%H%M%S).tgz
tar czf "$NAME" results/week3_lambda03/summary.json results/week3_lambda03/summary.md \
  results/week3_lambda3/summary.json results/week3_lambda3/summary.md \
  results/week3_longbudget/summary.json results/week3_longbudget/summary.md results/week3_longbudget/hv_curves.png
echo "send back: $PWD/$NAME"
