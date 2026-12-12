#!/usr/bin/env bash
# Summarise + certify a finished result directory and pack the small files to send back.
# Usage: ./collect.sh results/week2_phaseA [certify workers, default 24]
set -euo pipefail
cd "$(dirname "$0")"
# uses whatever `python` is active (your conda env); no venv activation
DIR=${1:?result directory}
nice -n 19 python scripts/summarize_grid.py "$DIR"
nice -n 19 python scripts/certify_fronts.py "$DIR" --W 6 --workers "${2:-24}"
NAME=$(basename "$DIR")_return_$(date +%Y%m%d_%H%M%S).tgz
tar czf "$NAME" -C "$DIR" summary.json summary.md hv_curves.png fronts.png certified_fronts.json certified_fronts.md protocol_used.yaml
echo "send back: $PWD/$NAME ($(du -h "$NAME" | cut -f1))"
