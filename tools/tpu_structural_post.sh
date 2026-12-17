#!/usr/bin/env bash
set -euo pipefail
n=$1
case "$n" in 6|7|8|9);; *) exit 2;; esac
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
H=$HOME/.cache/rsi-campaign-20261214/host/bin/python
D=.artifacts/tpu-campaign-20261214/round-0$n
"$H" -B tools/tpu_structural_feedback.py "$n" | tee "$D/feedback.log"
"$H" -B "$D/backup_memory.py" | tee "$D/restored.log"
if [[ $n == 9 ]]; then
  "$H" -B tools/tpu_campaign_insights.py --web | tee "$D/insights.log"
else
  "$H" -B tools/tpu_campaign_insights.py | tee "$D/insights.log"
fi