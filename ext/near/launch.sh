#!/bin/bash
# Retrain and rescore every arm of Section 5.2 (two seeds, one GPU per seed), then:
#   python mw_core.py ext/near/mw*.json ext/near/x_*mw*.json
#   python make_near_table.py
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs ext/near
export OMP_NUM_THREADS=2
G16="b-noscore;a-additive;c-feature;d-noscore-big;e-covinit;learned[0,.5);learned[.5,1);learned[.9,1);fixed[0,.5);fixed[0,1);fixed[.9,1)"
G64="b-noscore;a-additive;c-feature;learned[.5,1);fixed[0,.5);fixed[0,1)"
MW="b-noscore;a-additive;c-feature;d-noscore-big;e-covinit;learned[0,.5);learned[.5,1);learned[.9,1);fixed[0,.5);fixed[.9,1)"
MWB="fixed[0,1);fixed[0,.75);fixed[.5,1);fixed[.75,1);learned[.75,1);learned[0,.98)"
MWD="fixed[.9,1);fixed[0,1);fixed[0,.5);learned[.9,1)"
MW50="b-noscore;a-additive;c-feature;learned[.9,1);fixed[0,1);fixed[0,.5)"
B50="b-noscore;a-additive;c-feature;fixed[0,1);win[.9,1);fixed[0,.5)"
B64="b-noscore;a-additive;c-feature;fixed[0,1)"
SP="none:0:1;add:0:1;feat:0:1;add_fixed:0:1;add:0.9:1;add_fixed:0:0.5"
N="python -u nearcov.py --save"
E="python -u extensions.py --near"
for s in 0 1; do
  export CUDA_VISIBLE_DEVICES=$s
  setsid nohup bash -c "
    $N --target gmm --d 16 --seed $s --arms \"$G16\" --out ext/near/gmm16_s$s.json > logs/gmm16_s$s.log 2>&1
    $N --target gmm --d 64 --seed $s --arms \"$G64\" --out ext/near/gmm64_s$s.json > logs/gmm64_s$s.log 2>&1
    $N --target mw --d 16 --seed $s --arms \"$MWB\" --out ext/near/mw16b_s$s.json > logs/mw16b_s$s.log 2>&1
  " > /dev/null 2>&1 &
  setsid nohup bash -c "
    $N --target mw --d 16 --seed $s --arms \"$MW\" --out ext/near/mw16_s$s.json > logs/mw16_s$s.log 2>&1
    $N --target mw --d 16 --T 100 --seed $s --arms \"$MWD\" --out ext/near/mw16T100_s$s.json > logs/mw16T100_s$s.log 2>&1
    $N --target mw --d 50 --T 100 --seed $s --arms \"$MW50\" --out ext/near/mw50T100_s$s.json > logs/mw50T100_s$s.log 2>&1
  " > /dev/null 2>&1 &
  setsid nohup bash -c "
    $E --exp adjspec --target mw --d 50 --steps 4000 --seeds $s --spec \"$SP\" --out ext/near/x_as_mw50_s$s.json > logs/x_as_mw50_s$s.log 2>&1
    $E --exp fs --target mw --d 50 --steps 4000 --seeds $s --arms \"$B50\" --out ext/near/x_fs_mw50_s$s.json > logs/x_fs_mw50_s$s.log 2>&1
    $E --exp fs --target mw --steps 4000 --seeds $s --out ext/near/x_fs_mw_s$s.json > logs/x_fs_mw_s$s.log 2>&1
    $E --exp bms --target mw --d 50 --steps 4000 --seeds $s --buf 8 --arms \"$B50\" --inner 100 --new_rollouts 1 --out ext/near/x_bms0_mw50_s$s.json > logs/x_bms0_mw50_s$s.log 2>&1
    $E --exp bms --target mw --d 50 --steps 4000 --seeds $s --buf 8 --arms \"$B50\" --eta 10.0 --inner 100 --new_rollouts 1 --out ext/near/x_bms10_mw50_s$s.json > logs/x_bms10_mw50_s$s.log 2>&1
    $E --exp bms --target mw --steps 4000 --seeds $s --buf 8 --arms \"b-noscore;a-additive;c-feature;win[0,.5);win[.5,1);fixed[0,.5)\" --inner 100 --new_rollouts 1 --out ext/near/x_bms0_mw_s$s.json > logs/x_bms0_mw_s$s.log 2>&1
    $E --exp bms --target mw --steps 4000 --seeds $s --buf 8 --eta 10.0 --inner 100 --new_rollouts 1 --out ext/near/x_bms10_mw_s$s.json > logs/x_bms10_mw_s$s.log 2>&1
  " > /dev/null 2>&1 &
  setsid nohup bash -c "
    $E --exp adjoint --steps 4000 --seeds $s --out ext/near/x_adj_gmm_s$s.json > logs/x_adj_gmm_s$s.log 2>&1
    $E --exp adjspec --steps 4000 --seeds $s --spec \"add_fixed:0:0.5;add_fixed:0.9:1;add_fixed:0:1\" --out ext/near/x_adjfix_s$s.json > logs/x_adjfix_s$s.log 2>&1
    $E --exp fs --steps 4000 --seeds $s --out ext/near/x_fs_gmm_s$s.json > logs/x_fs_gmm_s$s.log 2>&1
    $E --exp bms --steps 4000 --seeds $s --buf 8 --inner 100 --new_rollouts 1 --out ext/near/x_bms0_gmm_s$s.json > logs/x_bms0_gmm_s$s.log 2>&1
    $E --exp bms --steps 4000 --seeds $s --buf 8 --eta 10.0 --inner 100 --new_rollouts 1 --out ext/near/x_bms10_gmm_s$s.json > logs/x_bms10_gmm_s$s.log 2>&1
    $E --exp bms --d 64 --steps 4000 --seeds $s --buf 8 --arms \"$B64\" --eta 10.0 --inner 100 --new_rollouts 1 --out ext/near/x_bms10_d64_s$s.json > logs/x_bms10_d64_s$s.log 2>&1
    $E --exp fs --d 64 --steps 4000 --seeds $s --arms \"$B64\" --out ext/near/x_fs_d64_s$s.json > logs/x_fs_d64_s$s.log 2>&1
  " > /dev/null 2>&1 &
done
