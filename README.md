# When Does a Neural Sampler Actually Need the Target Score?

Code and raw results for the paper *When Does a Neural Sampler Actually Need the Target
Score? Isolating the Role of Langevin Parameterisation* (Jian Xu, Delu Zeng, Qibin Zhao).

Most neural samplers for unnormalised densities add the target score to their drift,
`u = NN1(x,t) + NN2(t) * grad log pi(x)`. The experiments here vary only the score's
role (present, absent, as an input feature, active on a time window, learned or fixed
coefficient) inside one architecture family, under five training setups: PIS, Adjoint
Sampling, Flow Sampling, and the Bridge Matching Sampler with and without damping. All
targets have exact ground truth, so mode coverage is counted rather than inferred.

Every number in the paper can be regenerated from the two training scripts; the JSON
files shipped here are the exact outputs the tables and figures were built from.

## Contents

```
run_experiment.py          isolation study under PIS: all arms, window/scale/feature sweeps
extensions.py              gate diagnostics, fixed coefficient, higher dimension, Many-Well
                           window sweep, Adjoint Sampling, Flow Sampling, BMS
diagnose_as_divergence.py  traces the fixed-coefficient divergence under Adjoint Sampling
aggregate.py               per-arm, per-seed summaries of the extension results
make_figures.py            Figures 1, 2 and 4 from results/
make_fig_early.py          Figure 3 from ext/res/track_s*.json
sweeps/                    exact command lines behind results/
ext/commands.sh            exact command lines behind every file in ext/res*/
results/                   raw outputs of run_experiment.py (+ fig_samples.npz for Figure 1)
ext/res, res2, res3, res4  raw outputs of extensions.py
```

## Requirements

`python >= 3.9`, `torch >= 2.0`, `numpy`, `matplotlib` (see `requirements.txt`). One GPU
is enough and the code falls back to CPU. One arm at the default budget takes roughly 2 to
4 minutes on an NVIDIA A6000; the regression objectives at 4000 updates take longer.

## Quick check (about 15 minutes on one GPU)

```bash
python run_experiment.py --seeds 2 --out results/repro.json
```

This runs the seven arms of Table 1 on the Gaussian mixture and prints, per arm, energy
distance, mode-weight L1, mode coverage and parameter count.

## Isolation study (`run_experiment.py`)

All arms share the architecture family, the objective (PIS: Girsanov reverse KL on the
path measure), the optimiser and the budget. They differ only in whether and when the
drift may see `grad log pi(x)`:

| arm | drift |
|---|---|
| `a_additive` | `NN1(x,t) + NN2(t) * grad log pi(x)` |
| `b_noscore` | `NN1(x,t)` |
| `c_feature` | `NN1([x, grad log pi(x)], t)` |
| `d_noscore_big` | `b_noscore` with a 16x larger network |
| `e_noscore_covinit` | `b_noscore` from a mode-covering initialisation |
| `f_early` | score active only for `t < 0.5` |
| `g_late` | score active only for `t >= 0.5` |

| flag / file | what it varies | paper |
|---|---|---|
| default; `results_langparam*.json` | the seven arms above | Table 1 |
| `--gate_sweep`; `results_gate.json` | score on `[tau,1)` and on `[0,tau)` | Table 4, Fig. 2 |
| `--window_sweep`; `results_window.json` | score on an arbitrary window `[lo,hi)` | Table 5 |
| `--feat_sweep`; `feat_gate.json` | the same time-gating on the score as an input feature | Table 6 |
| `--scale_sweep`; `scale_*`, `fine_*`, `seed_*` | window width against mode separation `R` | Fig. 4, Tables 9, 10 |
| `--target mw`; `results_lp_mw.json`, `mw_ta.json` | Many-Well instead of the Gaussian mixture | Table 2 |
| `--steps`; `horizon_*.json` | 5x and 10x the training horizon | Table 7 |

```bash
cd sweeps
./sweep_strengthen.sh   # w_min vs R, plus the feature-gate sweep
./sweep_scale2.sh       # radii 4.5 and 7.5
./sweep_fine.sh         # refined widths inside each transition, 4 seeds
./sweep_horizon.sh      # 5x / 10x training horizon control
./sweep_fix.sh          # Many-Well with target-aware coverage, extra bracket seeds
```

## Other objectives, fixed coefficient, higher dimension (`extensions.py`)

Arms are given either by name (`--arms`) or as `kind:lo:hi[:coef]` (`--exp spec` for PIS,
`--exp adjspec` for Adjoint Sampling), with `kind` one of `none`, `add` (learned
coefficient, zero initialisation), `add_init` (learned, bias initialised at `sigma^2`),
`add_fixed` (fixed coefficient, by default the one the target takes at terminal time:
`sigma^2` for PIS and Adjoint Sampling, `1` for BMS, `gamma` for Flow Sampling) and `feat`
(score as an input feature), active on `[lo, hi)`.

| files in `ext/` | experiment | paper |
|---|---|---|
| `res/track_s*` | coefficient magnitude and coverage during training | Fig. 3 |
| `res/gatediag_s*`, `res/fixA_*`, `res/fixB_*` | learned vs bias-initialised vs fixed coefficient, by window | Table 8 |
| `res/adj_gmm_*`, `res/adjfix_*`, `res2/fs_gmm_*`, `res2/bms0_gmm_*`, `res2/bms10_gmm_*` | five objectives on the GMM | Table 12 |
| `res/dim_*`, `res/long_*`, `res/fixd64*`, `res/fixd128*`, `res2/*_d64_*` | higher dimension and more modes | Table 13 |
| `res/fixsep75_*`, `res/fixsep9_*` | fixed coefficient at larger mode separation | Section 8 |
| `res/mwgate_*`, `res/fixmw_*`, `res/adj_mw_*`, `res2/*_mw_*` | Many-Well window sweep and other objectives | Table 11, Section 9 |
| `res3/*`, `res4/*` | Many-Well at `d=50` under five objectives; `T=100` stability check | Table 14 |

```bash
cd ext
bash commands.sh          # every run; each line is an independent job
cd ..
python aggregate.py       # per-seed summary of ext/res*
python make_fig_early.py  # Figure 3
python make_figures.py    # Figures 1, 2 and 4
```

Flow Sampling has no public implementation; `extensions.py` follows Algorithm 1 of the
paper in Euclidean form. The Bridge Matching Sampler follows the authors' released code
(Gaussian prior, EDM schedule, independent coupling, Nelson target, damping `eta`),
adapted to `R^d` with the network and budget used here.

## Evaluation

Ground truth is used for evaluation only, never in training.

- **Gaussian mixture**: means and weights are known by construction.
- **Many-Well**: mode locations are the roots of the one-dimensional double well; mode
  weights come from a one-dimensional quadrature of the normalising constant.

Reported quantities: energy distance to exact reference samples, mode-weight L1, and mode
coverage. `modes_covered` counts a mode as covered when it receives more than 1% of the
sampler's mass. Each run also reports target-aware coverage `ta0.10`, `ta0.25` and
`ta0.50`, which count a mode as covered when it receives at least `c` times the mass the
target assigns it. On Many-Well only 16 of the 32 modes carry more than 1% of the
target's own mass, so exact target samples score 16/32 under the fixed rule and 32/32
under the target-aware one.

## License

MIT

## Near-mode and basin-core checks (Section 5.2)

Nearest-mean (GMM) and orthant (Many-Well) assignment ignore how far a sample lies from
its mode: the untrained reference process covers every mode under both. The checks of
Section 5.2 retrain every arm behind the main claims (seeds 0 and 1, original commands)
and score the stored samples near the modes.

```
nearcov.py         PIS arms; near-mode coverage on the GMM (distances in the span of the means)
extensions.py      --near: the same scoring for Adjoint Sampling, Flow Sampling and BMS
mw_core.py         Many-Well basin-core coverage from the stored samples -> ext/near/core_mw.json
make_near_table.py table cells of Tables 2, 3, 11, 12, 13 and 14 from ext/near/
```

A Many-Well sample lies in the core of its basin when every well coordinate satisfies
|x_i| > 1 (the well energy is convex there) and has energy below the barrier. The exact
commands are in `ext/near/launch.sh`; `ext/near/*.json` holds the results (samples are
not included, 4 MB per arm).
