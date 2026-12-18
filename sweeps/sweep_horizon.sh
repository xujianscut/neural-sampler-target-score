#!/bin/bash
# Run from this directory; results are written to ../results/ paths given by --out.
set -e
echo '##### S3: does a 5x/10x training horizon rescue the score-free / early arms? #####'
for st in 7500 15000; do
  echo "--- steps=$st"
  python -u ../run_experiment.py --gate_sweep --steps $st --seeds 1      --n_eval 20480 --out ../results/horizon_${st}.json
done
echo HORIZON_DONE
