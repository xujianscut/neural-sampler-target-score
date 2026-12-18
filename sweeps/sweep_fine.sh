#!/bin/bash
# Run from this directory; results are written to ../results/ paths given by --out.
set -e
# tighten each bracket with widths inside it, and raise the seed count to 4
python -u ../run_experiment.py --scale_sweep --sep 4.5 --widths 0.125,0.15,0.20    --steps 1500 --seeds 4 --n_eval 20480 --out ../results/fine_sep4.5.json
python -u ../run_experiment.py --scale_sweep --sep 6 --widths 0.30,0.35,0.40    --steps 1500 --seeds 4 --n_eval 20480 --out ../results/fine_sep6.json
python -u ../run_experiment.py --scale_sweep --sep 7.5 --widths 0.55,0.60,0.65    --steps 1500 --seeds 4 --n_eval 20480 --out ../results/fine_sep7.5.json
echo FINE_DONE
