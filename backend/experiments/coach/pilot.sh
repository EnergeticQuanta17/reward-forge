#!/bin/bash
# warm start, then held-out test of the untrained and the warm-started model (from backend/)
set -e
R=experiments/coach/run.sh; O=runs/coach/round2
[ -f $O/sft/ok ] || { bash $R sft --out $O/sft --steps 40 --lr 1e-4; touch $O/sft/ok; }
bash $R test --out $O --tag base --dog-steps 6000000
bash $R test --out $O --tag sft --init $O/sft/adapter --dog-steps 6000000
