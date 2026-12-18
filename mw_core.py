"""Basin-core coverage on Many-Well, from samples saved by nearcov.py / extensions.py --near.

A sample counts for basin k (sign pattern of the well coordinates) only if every well
coordinate lies in the core of its well: the region where the well energy
x^4 - 6x^2 - 0.5x is convex (|x| > 1) and below the barrier between the wells.
Orthant assignment alone also counts samples far out or on the barrier; the core rule
does not, and it does not penalise a basin that is populated more widely than the
target (the T=50 Euler discretisation widens every arm in the well coordinates).

  core_cov   basins holding more than 1% of all samples inside their core
  core_mass  fraction of samples inside the core of their basin

    python mw_core.py ext/near/mw16_s0.json ...   ->  ext/near/core_mw.json
"""
import glob, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_experiment import ManyWell

E = lambda x: x**4 - 6*x**2 - 0.5*x
g = torch.linspace(-0.5, 0.5, 200001, dtype=torch.float64)
E_BAR = E(g).max().item()                       # barrier energy (local maximum near 0)


def core_metrics(x, m, K):
    x = x[torch.isfinite(x).all(-1)].double()
    w = x[:, :m]
    inside = ((w.abs() > 1.0) & (E(w) < E_BAR)).all(-1)
    b = (w > 0).long()
    idx = torch.zeros(x.shape[0], dtype=torch.long)
    for j in range(m):
        idx = idx*2 + b[:, j]
    n = max(x.shape[0], 1)
    cw = torch.bincount(idx[inside], minlength=K).double()/n
    return {'core_cov': int((cw > 0.01).sum()), 'core_mass': inside.double().mean().item() if x.shape[0] else 0.0}


out = {}
files = sys.argv[1:]
assert files, 'no JSON files given'
for f in files:
    d = json.load(open(f))
    a = d['args']
    if a.get('target') != 'mw':
        continue
    tgt = ManyWell(d=a['d'], m=a['m'])
    torch.manual_seed(0)
    res = {'exact target': core_metrics(tgt.sample(20480).cpu(), tgt.m, tgt.K),
           'reference process': core_metrics(a['sigma']*torch.randn(20480, tgt.d), tgt.m, tgt.K)}
    for r in d['runs']:
        if r['arm'] in res:
            continue
        cand = [f.replace('.json', f"__{r['arm']}.pt"), f.replace('.json', f"__s{r.get('seed')}_{r['arm']}.pt")]
        p = [c for c in cand if os.path.exists(c)]
        assert p, (f, r['arm'])
        res[r['arm']] = core_metrics(torch.load(p[0]), tgt.m, tgt.K)
    out[os.path.basename(f)] = res
    print(os.path.basename(f), {k: (v['core_cov'], round(v['core_mass'], 3)) for k, v in res.items()}, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(files[0]), 'core_mw.json'), 'w'), indent=1)
print('E_barrier', E_BAR)
