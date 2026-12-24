#!/usr/bin/env bash
set -euo pipefail
n=$1
case "$n" in 6|7|8|9|10);; *) exit 2;; esac
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
H=$HOME/.cache/rsi-campaign-20261214/host/bin/python
printf -v D '.artifacts/tpu-campaign-20261214/round-%02d' "$n"
"$H" -B tools/tpu_structural_feedback.py "$n" | tee "$D/feedback.log"
"$H" -B "$D/backup_memory.py" | tee "$D/restored.log"
if (( n >= 9 )); then
  "$H" -B tools/tpu_campaign_insights.py --web | tee "$D/insights.log"
else
  "$H" -B tools/tpu_campaign_insights.py | tee "$D/insights.log"
fi
if [[ $n == 10 ]]; then
  "$H" -B tools/tpu_structural_verify.py "$n"
  "$H" -B tools/tpu_structural_replay.py "$n"
fi
