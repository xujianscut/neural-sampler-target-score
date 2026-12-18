#!/bin/bash
# Run from this directory; results are written to ../results/ paths given by --out.
set -e
echo '##### S1: w_min scaling vs mode separation R (sigma=2 fixed) #####'
for sep in 3 6 9; do
  echo "--- sep=$sep"
  python -u ../run_experiment.py --scale_sweep --sep $sep --sigma 2.0      --steps 1500 --seeds 2 --n_eval 20480 --out ../results/scale_sep${sep}.json
done
echo '##### S2: time-gated FEATURE score (is the window about score info?) #####'
python -u ../run_experiment.py --feat_sweep --steps 1500 --seeds 2    --n_eval 20480 --out ../results/feat_gate.json
echo STRENGTHEN_DONE
