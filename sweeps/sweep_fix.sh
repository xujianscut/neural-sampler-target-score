#!/bin/bash
# Run from this directory; results are written to ../results/ paths given by --out.
set -e
echo '### MW with target-aware coverage + per-mode weights'
python -u ../run_experiment.py --target mw --steps 1500 --seeds 2 --n_eval 20480 --out ../results/mw_ta.json
echo '### extra seeds at the bracket upper endpoints'
python -u ../run_experiment.py --scale_sweep --sep 6   --widths 0.50 --steps 1500 --seeds 4 --n_eval 20480 --out ../results/seed_sep6_w050.json
python -u ../run_experiment.py --scale_sweep --sep 7.5 --widths 0.75 --steps 1500 --seeds 4 --n_eval 20480 --out ../results/seed_sep75_w075.json
echo FIX_DONE
