#!/bin/bash
# Run from this directory; results are written to ../results/ paths given by --out.
set -e
for sep in 4.5 7.5; do
  echo "--- sep=$sep"
  python -u ../run_experiment.py --scale_sweep --sep $sep --sigma 2.0      --steps 1500 --seeds 2 --n_eval 20480 --out ../results/scale_sep${sep}.json
done
echo SCALE2_DONE
