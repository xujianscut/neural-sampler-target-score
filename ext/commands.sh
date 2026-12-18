#!/bin/bash
# Exact invocations behind every file in ext/res*/, regenerated from the arguments
# stored inside each result file. Run from this directory (ext/). Each line is one
# independent job; distribute them over GPUs as convenient.
set -e

# ---- res/: Gate diagnostics, fixed coefficient, higher dimension, Many-Well window sweep, Adjoint Sampling (Sections 7 and 9, Tables 3-5, Figure 2, Appendix C)
python -u ../extensions.py --exp adjoint --steps 4000 --seeds 0 --out res/adj_gmm_s0.json
python -u ../extensions.py --exp adjoint --steps 4000 --seeds 1 --out res/adj_gmm_s1.json
python -u ../extensions.py --exp adjoint --steps 4000 --seeds 2 --out res/adj_gmm_s2.json
python -u ../extensions.py --exp adjoint --target mw --steps 4000 --seeds 0 --out res/adj_mw_s0.json
python -u ../extensions.py --exp adjoint --target mw --steps 4000 --seeds 1 --out res/adj_mw_s1.json
python -u ../extensions.py --exp adjspec --steps 4000 --seeds 0 --spec 'add_fixed:0:0.5;add_fixed:0.9:1;add_fixed:0:1' --out res/adjfix_s0.json
python -u ../extensions.py --exp adjspec --steps 4000 --seeds 1 --spec 'add_fixed:0:0.5;add_fixed:0.9:1;add_fixed:0:1' --out res/adjfix_s1.json
python -u ../extensions.py --exp dim --d 128 --seeds 0 --out res/dim_d128_K8_s0.json
python -u ../extensions.py --exp dim --d 128 --seeds 1 --out res/dim_d128_K8_s1.json
python -u ../extensions.py --exp dim --K 16 --seeds 0 --out res/dim_d16_K16_s0.json
python -u ../extensions.py --exp dim --K 16 --seeds 1 --out res/dim_d16_K16_s1.json
python -u ../extensions.py --exp dim --K 32 --seeds 0 --out res/dim_d16_K32_s0.json
python -u ../extensions.py --exp dim --K 32 --seeds 1 --out res/dim_d16_K32_s1.json
python -u ../extensions.py --exp dim --d 64 --K 16 --seeds 0 --out res/dim_d64_K16_s0.json
python -u ../extensions.py --exp dim --d 64 --K 16 --seeds 1 --out res/dim_d64_K16_s1.json
python -u ../extensions.py --exp dim --d 64 --seeds 0 --out res/dim_d64_K8_s0.json
python -u ../extensions.py --exp dim --d 64 --seeds 1 --out res/dim_d64_K8_s1.json
python -u ../extensions.py --exp spec --seeds 0 --spec 'add_fixed:0:0.1;add_fixed:0:0.25;add_fixed:0:0.75;add_fixed:0.25:0.5;add_fixed:0.5:0.75;add_fixed:0.25:0.75' --out res/fixA_s0.json
python -u ../extensions.py --exp spec --seeds 1 --spec 'add_fixed:0:0.1;add_fixed:0:0.25;add_fixed:0:0.75;add_fixed:0.25:0.5;add_fixed:0.5:0.75;add_fixed:0.25:0.75' --out res/fixA_s1.json
python -u ../extensions.py --exp spec --seeds 2 --spec 'add_fixed:0:0.1;add_fixed:0:0.25;add_fixed:0:0.75;add_fixed:0.25:0.5;add_fixed:0.5:0.75;add_fixed:0.25:0.75' --out res/fixA_s2.json
python -u ../extensions.py --exp spec --seeds 0 --spec 'add_fixed:0.75:1;add_fixed:0:0.5:1;add_fixed:0:0.5:8;add_fixed:0:1:1;add_fixed:0:1:8' --out res/fixB_s0.json
python -u ../extensions.py --exp spec --seeds 1 --spec 'add_fixed:0.75:1;add_fixed:0:0.5:1;add_fixed:0:0.5:8;add_fixed:0:1:1;add_fixed:0:1:8' --out res/fixB_s1.json
python -u ../extensions.py --exp spec --seeds 2 --spec 'add_fixed:0.75:1;add_fixed:0:0.5:1;add_fixed:0:0.5:8;add_fixed:0:1:1;add_fixed:0:1:8' --out res/fixB_s2.json
python -u ../extensions.py --exp spec --d 128 --seeds 0 --spec 'add_fixed:0:1;add_fixed:0:0.5' --out res/fixd128K8_s0.json
python -u ../extensions.py --exp spec --d 128 --seeds 1 --spec 'add_fixed:0:1;add_fixed:0:0.5' --out res/fixd128K8_s1.json
python -u ../extensions.py --exp spec --d 64 --K 16 --seeds 0 --spec 'add_fixed:0:1;add_fixed:0:0.5' --out res/fixd64K16_s0.json
python -u ../extensions.py --exp spec --d 64 --K 16 --seeds 1 --spec 'add_fixed:0:1;add_fixed:0:0.5' --out res/fixd64K16_s1.json
python -u ../extensions.py --exp spec --d 64 --seeds 0 --spec 'add_fixed:0:1;add_fixed:0:0.5' --out res/fixd64K8_s0.json
python -u ../extensions.py --exp spec --d 64 --seeds 1 --spec 'add_fixed:0:1;add_fixed:0:0.5' --out res/fixd64K8_s1.json
python -u ../extensions.py --exp spec --d 64 --spec 'add_fixed:0.5:1;add_fixed:0.25:0.75' --out res/fixd64K8b.json
python -u ../extensions.py --exp spec --target mw --seeds 0 --spec 'add_fixed:0:1;add_fixed:0:0.5;add_fixed:0:0.75;add_fixed:0.5:1;add_fixed:0.75:1;add_fixed:0.9:1' --out res/fixmw_s0.json
python -u ../extensions.py --exp spec --target mw --seeds 1 --spec 'add_fixed:0:1;add_fixed:0:0.5;add_fixed:0:0.75;add_fixed:0.5:1;add_fixed:0.75:1;add_fixed:0.9:1' --out res/fixmw_s1.json
python -u ../extensions.py --exp spec --sep 7.5 --seeds 0 --spec 'add_fixed:0:1;add_fixed:0:0.5;add_fixed:0.5:1;add:0:1' --out res/fixsep75_s0.json
python -u ../extensions.py --exp spec --sep 7.5 --seeds 1 --spec 'add_fixed:0:1;add_fixed:0:0.5;add_fixed:0.5:1;add:0:1' --out res/fixsep75_s1.json
python -u ../extensions.py --exp spec --sep 9.0 --seeds 0 --spec 'add_fixed:0:1;add_fixed:0:0.5;add_fixed:0.5:1;add:0:1' --out res/fixsep9_s0.json
python -u ../extensions.py --exp spec --sep 9.0 --seeds 1 --spec 'add_fixed:0:1;add_fixed:0:0.5;add_fixed:0.5:1;add:0:1' --out res/fixsep9_s1.json
python -u ../extensions.py --exp gatediag --seeds 0 --out res/gatediag_s0.json
python -u ../extensions.py --exp gatediag --seeds 1 --out res/gatediag_s1.json
python -u ../extensions.py --exp gatediag --seeds 2 --out res/gatediag_s2.json
python -u ../extensions.py --exp dim --d 64 --K 16 --steps 6000 --seeds 0 --arms 'b-noscore;a-additive;c-feature;win[0,.5);win[.5,1)' --out res/long_d64_K16_s0.json
python -u ../extensions.py --exp dim --d 64 --K 16 --steps 6000 --seeds 1 --arms 'b-noscore;a-additive;c-feature;win[0,.5);win[.5,1)' --out res/long_d64_K16_s1.json
python -u ../extensions.py --exp dim --d 64 --steps 6000 --seeds 0 --arms 'b-noscore;a-additive;c-feature;win[0,.5);win[.5,1)' --out res/long_d64_K8_s0.json
python -u ../extensions.py --exp dim --d 64 --steps 6000 --seeds 1 --arms 'b-noscore;a-additive;c-feature;win[0,.5);win[.5,1)' --out res/long_d64_K8_s1.json
python -u ../extensions.py --exp mwgate --target mw --seeds 0 --out res/mwgate_s0.json
python -u ../extensions.py --exp mwgate --target mw --seeds 1 --out res/mwgate_s1.json
python -u ../extensions.py --exp spec --seeds 0 --dense_track --spec 'add:0:0.5;add_fixed:0:0.5;add:0:1;none:0:1;add:0.5:1' --out res/track_s0.json
python -u ../extensions.py --exp spec --seeds 1 --dense_track --spec 'add:0:0.5;add_fixed:0:0.5;add:0:1;none:0:1;add:0.5:1' --out res/track_s1.json

# ---- res2/: Flow Sampling and the Bridge Matching Sampler with and without damping (Table 4, Table 5, Appendix C)
python -u ../extensions.py --exp bms --steps 4000 --seeds 0 --buf 8 --inner 100 --new_rollouts 1 --out res2/bms0_gmm_s0.json
python -u ../extensions.py --exp bms --steps 4000 --seeds 1 --buf 8 --inner 100 --new_rollouts 1 --out res2/bms0_gmm_s1.json
python -u ../extensions.py --exp bms --steps 4000 --seeds 2 --buf 8 --inner 100 --new_rollouts 1 --out res2/bms0_gmm_s2.json
python -u ../extensions.py --exp bms --target mw --steps 4000 --seeds 0 --buf 8 --arms 'b-noscore;a-additive;c-feature;win[0,.5);win[.5,1);fixed[0,.5)' --inner 100 --new_rollouts 1 --out res2/bms0_mw_s0.json
python -u ../extensions.py --exp bms --target mw --steps 4000 --seeds 1 --buf 8 --arms 'b-noscore;a-additive;c-feature;win[0,.5);win[.5,1);fixed[0,.5)' --inner 100 --new_rollouts 1 --out res2/bms0_mw_s1.json
python -u ../extensions.py --exp bms --d 64 --steps 4000 --seeds 0 --buf 8 --arms 'b-noscore;a-additive;c-feature;fixed[0,1)' --eta 10.0 --inner 100 --new_rollouts 1 --out res2/bms10_d64_s0.json
python -u ../extensions.py --exp bms --d 64 --steps 4000 --seeds 1 --buf 8 --arms 'b-noscore;a-additive;c-feature;fixed[0,1)' --eta 10.0 --inner 100 --new_rollouts 1 --out res2/bms10_d64_s1.json
python -u ../extensions.py --exp bms --steps 4000 --seeds 0 --buf 8 --eta 10.0 --inner 100 --new_rollouts 1 --out res2/bms10_gmm_s0.json
python -u ../extensions.py --exp bms --steps 4000 --seeds 1 --buf 8 --eta 10.0 --inner 100 --new_rollouts 1 --out res2/bms10_gmm_s1.json
python -u ../extensions.py --exp bms --steps 4000 --seeds 2 --buf 8 --eta 10.0 --inner 100 --new_rollouts 1 --out res2/bms10_gmm_s2.json
python -u ../extensions.py --exp bms --target mw --steps 4000 --seeds 0 --buf 8 --eta 10.0 --inner 100 --new_rollouts 1 --out res2/bms10_mw_s0.json
python -u ../extensions.py --exp bms --target mw --steps 4000 --seeds 1 --buf 8 --eta 10.0 --inner 100 --new_rollouts 1 --out res2/bms10_mw_s1.json
python -u ../extensions.py --exp fs --d 64 --steps 4000 --seeds 0 --arms 'b-noscore;a-additive;c-feature;fixed[0,1)' --out res2/fs_d64_s0.json
python -u ../extensions.py --exp fs --d 64 --steps 4000 --seeds 1 --arms 'b-noscore;a-additive;c-feature;fixed[0,1)' --out res2/fs_d64_s1.json
python -u ../extensions.py --exp fs --steps 4000 --seeds 0 --out res2/fs_gmm_s0.json
python -u ../extensions.py --exp fs --steps 4000 --seeds 1 --out res2/fs_gmm_s1.json
python -u ../extensions.py --exp fs --steps 4000 --seeds 2 --out res2/fs_gmm_s2.json
python -u ../extensions.py --exp fs --target mw --steps 4000 --seeds 0 --out res2/fs_mw_s0.json
python -u ../extensions.py --exp fs --target mw --steps 4000 --seeds 1 --out res2/fs_mw_s1.json

# ---- res3/: Many-Well at d=50 under five objectives, T=50 (Table C.10)
python -u ../extensions.py --exp adjspec --target mw --d 50 --steps 4000 --seeds 0 --spec 'none:0:1;add:0:1;feat:0:1;add_fixed:0:1;add:0.9:1;add_fixed:0:0.5' --out res3/as_mw50_s0.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --steps 4000 --seeds 1 --spec 'none:0:1;add:0:1;feat:0:1;add_fixed:0:1;add:0.9:1;add_fixed:0:0.5' --out res3/as_mw50_s1.json
python -u ../extensions.py --exp bms --target mw --d 50 --steps 4000 --seeds 0 --buf 8 --arms 'b-noscore;a-additive;c-feature;fixed[0,1);win[.9,1);fixed[0,.5)' --inner 100 --new_rollouts 1 --out res3/bms0_mw50_s0.json
python -u ../extensions.py --exp bms --target mw --d 50 --steps 4000 --seeds 1 --buf 8 --arms 'b-noscore;a-additive;c-feature;fixed[0,1);win[.9,1);fixed[0,.5)' --inner 100 --new_rollouts 1 --out res3/bms0_mw50_s1.json
python -u ../extensions.py --exp bms --target mw --d 50 --steps 4000 --seeds 0 --buf 8 --arms 'b-noscore;a-additive;c-feature;fixed[0,1);win[.9,1);fixed[0,.5)' --eta 10.0 --inner 100 --new_rollouts 1 --out res3/bms10_mw50_s0.json
python -u ../extensions.py --exp bms --target mw --d 50 --steps 4000 --seeds 1 --buf 8 --arms 'b-noscore;a-additive;c-feature;fixed[0,1);win[.9,1);fixed[0,.5)' --eta 10.0 --inner 100 --new_rollouts 1 --out res3/bms10_mw50_s1.json
python -u ../extensions.py --exp fs --target mw --d 50 --steps 4000 --seeds 0 --arms 'b-noscore;a-additive;c-feature;fixed[0,1);win[.9,1);fixed[0,.5)' --out res3/fs_mw50_s0.json
python -u ../extensions.py --exp fs --target mw --d 50 --steps 4000 --seeds 1 --arms 'b-noscore;a-additive;c-feature;fixed[0,1);win[.9,1);fixed[0,.5)' --out res3/fs_mw50_s1.json
python -u ../extensions.py --exp spec --target mw --d 50 --seeds 0 --spec 'none:0:1;add:0:1;feat:0:1;add_fixed:0:1;add:0.9:1;add_fixed:0:0.5' --out res3/pis_mw50_s0.json
python -u ../extensions.py --exp spec --target mw --d 50 --seeds 1 --spec 'none:0:1;add:0:1;feat:0:1;add_fixed:0:1;add:0.9:1;add_fixed:0:0.5' --out res3/pis_mw50_s1.json

# ---- res4/: Many-Well at d=50, PIS and Adjoint Sampling at T=100 (Euler stability check), and Adjoint Sampling fixed-coefficient controls at d=16 (Table C.10, Section 9)
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 0 --spec add:0:1 --out res4/as100_add_0_1_s0.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 1 --spec add:0:1 --out res4/as100_add_0_1_s1.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 0 --spec add:0.9:1 --out res4/as100_add_0_9_1_s0.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 1 --spec add:0.9:1 --out res4/as100_add_0_9_1_s1.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 0 --spec add_fixed:0:0.5 --out res4/as100_add_fixed_0_0_5_s0.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 1 --spec add_fixed:0:0.5 --out res4/as100_add_fixed_0_0_5_s1.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 0 --spec add_fixed:0:1 --out res4/as100_add_fixed_0_1_s0.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 1 --spec add_fixed:0:1 --out res4/as100_add_fixed_0_1_s1.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 0 --spec feat:0:1 --out res4/as100_feat_0_1_s0.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 1 --spec feat:0:1 --out res4/as100_feat_0_1_s1.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 0 --spec none:0:1 --out res4/as100_none_0_1_s0.json
python -u ../extensions.py --exp adjspec --target mw --d 50 --T 100 --steps 4000 --seeds 1 --spec none:0:1 --out res4/as100_none_0_1_s1.json
python -u ../extensions.py --exp adjspec --target mw --steps 4000 --seeds 0 --spec 'add_fixed:0:1;add_fixed:0:0.5' --out res4/as16fix_s0.json
python -u ../extensions.py --exp adjspec --target mw --steps 4000 --seeds 1 --spec 'add_fixed:0:1;add_fixed:0:0.5' --out res4/as16fix_s1.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 0 --spec add:0:1 --out res4/pis100_add_0_1_s0.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 1 --spec add:0:1 --out res4/pis100_add_0_1_s1.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 0 --spec add:0.9:1 --out res4/pis100_add_0_9_1_s0.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 1 --spec add:0.9:1 --out res4/pis100_add_0_9_1_s1.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 0 --spec add_fixed:0:0.5 --out res4/pis100_add_fixed_0_0_5_s0.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 1 --spec add_fixed:0:0.5 --out res4/pis100_add_fixed_0_0_5_s1.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 0 --spec add_fixed:0:1 --out res4/pis100_add_fixed_0_1_s0.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 1 --spec add_fixed:0:1 --out res4/pis100_add_fixed_0_1_s1.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 0 --spec feat:0:1 --out res4/pis100_feat_0_1_s0.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 1 --spec feat:0:1 --out res4/pis100_feat_0_1_s1.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 0 --spec none:0:1 --out res4/pis100_none_0_1_s0.json
python -u ../extensions.py --exp spec --target mw --d 50 --T 100 --seeds 1 --spec none:0:1 --out res4/pis100_none_0_1_s1.json

