"""Print per-arm, per-seed summaries of the extension results.

    python aggregate.py            # all of ext/res, ext/res2, ext/res3, ext/res4
    python aggregate.py ext/res3   # one folder

For each configuration (objective, damping, target, dimension, modes, separation, T,
budget) and arm: modes covered (> 1% of the sampler's mass), target-aware coverage
(w_hat_k >= 0.25 w*_k) and mode-weight L1, listed by seed.
"""
import collections, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
dirs = sys.argv[1:] or [os.path.join(HERE, 'ext', d) for d in ('res', 'res2', 'res3', 'res4')]
OBJ = {'adjoint': 'AS', 'adjspec': 'AS', 'fs': 'FS', 'bms': 'BMS'}
for d in dirs:
    files = sorted(glob.glob(os.path.join(d, '*.json')))
    assert files, f'no result files in {d}'
    G = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in files:
        R = json.load(open(f)); A = R['args']
        K = A['K'] if A['target'] == 'gmm' else 2 ** A['m']
        obj = OBJ.get(A['exp'], 'PIS') + (f" eta={A['eta']}" if A['exp'] == 'bms' else '')
        key = (f"{obj} {A['target']} d={A['d']} K={K} sep={A['sep']} T={A['T']} "
               f"steps={A['steps']}{' [track]' if A.get('dense_track') else ''}")
        for r in R['runs']:
            G[key][r['arm']].append((r['seed'], r['modes_covered'], r['ta0.25'], round(r['mode_w_l1'], 3)))
    print(f'=================== {os.path.relpath(d, HERE)}')
    for k in sorted(G):
        print('##', k)
        for arm, v in G[k].items():
            v = sorted(set(v))
            print(f"  {arm:24s} modes={[x[1] for x in v]} ta25={[x[2] for x in v]} L1={[x[3] for x in v]}")
