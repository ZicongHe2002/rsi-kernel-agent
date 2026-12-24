#!/usr/bin/env bash
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
  echo 'Usage: tpu_structural_run.sh {6|7|8|9|10} [all|cpu|prepare|resume]' >&2
  exit 2
fi
n=$1
mode=${2-all}
case "$n" in 6|7|8|9|10);; *) exit 2;; esac
case "$mode" in all|cpu|prepare|resume);; *) exit 2;; esac
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
H=$HOME/.cache/rsi-campaign-20261214/host/bin/python
P=$HOME/.cache/rsi-cpu-validation-20261211-pk/venv/bin/python
U=$HOME/.cache/rsi-tpu-campaign-20261211-client/venv/bin/python
printf -v D '.artifacts/tpu-campaign-20261214/round-%02d' "$n"
# watch.py validates the sealed intent and can recover a missing submission receipt.
# Resuming must never create a new intent, even if state was accidentally moved.
if [[ $mode == resume && ! -f $D/state/intent.json ]]; then
  echo "Cannot resume $D without a saved submission intent" >&2
  exit 2
fi
if [[ $mode == all || $mode == cpu ]]; then
  if [[ $n == 9 && ! -f .artifacts/tpu-campaign-20261214/round-09-dry-run/research/latest.json ]]; then
    "$H" -B tools/tpu_campaign_insights.py --web --round-09-dry-run
  fi
  "$H" -B tools/tpu_structural_round.py "$n"
  "$P" -B "$D/build.py" build | tee "$D/cpu-summary.log"
  "$P" -B "$D/flow.py" --admit
  "$P" -B "$D/layout.py" | tee "$D/layout.log"
  if [[ $mode == cpu ]]; then exit 0; fi
fi
if [[ $mode == all || $mode == prepare ]]; then
  if [[ $n == 10 ]]; then
    "$H" -B "${RSI_ROUND_CHECKER:-.artifacts/optional-round-skills-20261217/round_skills.py}" check --plan "$D/plan.json" --state "$D/state"
  fi
  "$U" -B "$D/flow.py" --prepare
  "$U" -B "$D/transfer_check.py"
  if [[ ! -f $D/state/submission.json && ! -f $D/state/intent.json ]]; then
    "$U" -B "$D/flow.py" --submit
  fi
fi
"$U" -B "$D/watch.py" | tee -a "$D/watch.log"
"$H" -B tools/tpu_structural_round.py "$n" verify
"$P" -B "$D/verify.py" --audit | tee "$D/collect.log"
bash tools/tpu_structural_post.sh "$n"
