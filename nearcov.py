"""Distance-aware mode coverage.

The nearest-mean (GMM) and orthant (Many-Well) assignments used for `modes_covered` are
scale-invariant: on the GMM every mean has the same norm, so the label of a sample
depends only on its direction. This script retrains the key PIS arms and adds metrics
that also require samples to lie near the mode they are assigned to.

Distances are measured in the mode subspace, the coordinates that decide which mode a
sample belongs to: the span of the GMM means, or the Many-Well well coordinates. The
remaining coordinates carry no mode identity (Many-Well: independent Gaussians), so a
sampler whose spread in them is slightly off is not counted as missing the mode.
For each mode k, r95_k is the 95th percentile of ||P(x - c_k)|| over exact target
samples assigned to k (c_k: the GMM mean, or the Many-Well basin minimum). A generated
sample counts for mode k only if it is assigned to k and lies within r95_k.

  near_cov   number of modes holding more than 1% of ALL generated samples under that rule
  near_mass  fraction of generated samples that lie within r95 of their assigned mode
  *_full     the same with distances in the full space

Reported next to the original coverage, target-aware coverage, mode-weight L1 and energy
distance. The exact target itself and the uncontrolled reference process (zero drift)
are evaluated with the same code. With --save, generated samples are stored next to
the JSON file.

    python nearcov.py --target gmm --d 16 --K 8 --seed 0 --out ext/near/gmm16_s0.json
"""
import os, sys, argparse, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import run_experiment as L
from run_experiment import GMM, ManyWell, energy_distance, rollout, pis_loss
from extensions import Ctrl

DEV = L.DEV


def centres(tgt):
    if isinstance(tgt, GMM):
        return tgt.mu
    g = torch.linspace(-4, 4, 400001, device=DEV, dtype=torch.float64)
    e = g**4 - 6*g**2 - 0.5*g
    pos = g[g > 0][e[g > 0].argmin()].item()
    neg = g[g < 0][e[g < 0].argmin()].item()
    idx = torch.arange(tgt.K, device=DEV)
    bits = ((idx[:, None] >> torch.arange(tgt.m - 1, -1, -1, device=DEV)[None]) & 1).float()
    c = torch.zeros(tgt.K, tgt.d, device=DEV)
    c[:, :tgt.m] = bits*pos + (1 - bits)*neg
    return c


def assign(tgt, x):
    if isinstance(tgt, GMM):
        return ((x[:, None, :] - tgt.mu[None])**2).sum(-1).argmin(1)
    b = (x[:, :tgt.m] > 0).long()
    idx = torch.zeros(x.shape[0], dtype=torch.long, device=DEV)
    for j in range(tgt.m):
        idx = idx*2 + b[:, j]
    return idx


def mode_basis(tgt):
    """Orthonormal columns spanning the coordinates that decide the mode."""
    if isinstance(tgt, GMM):
        q, _ = torch.linalg.qr(tgt.mu.T)          # d x K, span of the means
        return q
    e = torch.zeros(tgt.d, tgt.m, device=DEV)
    e[torch.arange(tgt.m), torch.arange(tgt.m)] = 1.0
    return e


class NearMetric:
    def __init__(self, tgt, n_ref=2000000, chunk=100000):
        self.tgt, self.c, self.P = tgt, centres(tgt), mode_basis(tgt)
        ks, ds, df = [], [], []
        for _ in range(n_ref // chunk):
            x = tgt.sample(chunk)
            k = assign(tgt, x)
            ks.append(k)
            ds.append(((x - self.c[k]) @ self.P).norm(dim=-1))
            df.append((x - self.c[k]).norm(dim=-1))
        k, dist, dfull = torch.cat(ks), torch.cat(ds), torch.cat(df)
        self.r95 = torch.full((tgt.K,), float('nan'), device=DEV)
        self.r95_full = torch.full((tgt.K,), float('nan'), device=DEV)
        for j in range(tgt.K):
            sel = k == j
            if sel.sum() >= 50:
                self.r95[j] = torch.quantile(dist[sel], 0.95)
                self.r95_full[j] = torch.quantile(dfull[sel], 0.95)
        assert torch.isfinite(self.r95).all(), 'a mode has too few target samples for r95'

    @torch.no_grad()
    def __call__(self, x, ref):
        tgt = self.tgt
        x = x[torch.isfinite(x).all(-1)]
        k = assign(tgt, x)
        diff = x - self.c[k]
        near = (diff @ self.P).norm(dim=-1) <= self.r95[k]
        near_f = diff.norm(dim=-1) <= self.r95_full[k]
        n = max(x.shape[0], 1)
        mw = torch.bincount(k, minlength=tgt.K).float()/n
        nw = torch.bincount(k[near], minlength=tgt.K).float()/n
        nwf = torch.bincount(k[near_f], minlength=tgt.K).float()/n
        return {'modes_covered': int((mw > 0.01).sum()),
                'ta0.25': int((mw >= 0.25*tgt.w).sum()),
                'mode_w_l1': (mw - tgt.w).abs().sum().item(),
                'near_cov': int((nw > 0.01).sum()),
                'near_mass': near.float().mean().item() if x.shape[0] else 0.0,
                'near_cov_full': int((nwf > 0.01).sum()),
                'near_mass_full': near_f.float().mean().item() if x.shape[0] else 0.0,
                'n_finite': int(x.shape[0]),
                'ed': energy_distance(x, ref) if x.shape[0] else float('nan'),
                'near_w': nw.tolist()}


def train(tgt, kind, lo, hi, seed, a, hidden=256, layers=3, s0=0.0):
    torch.manual_seed(seed)
    ctrl = Ctrl(tgt.d, kind, lo, hi, hidden=hidden, layers=layers, sigma=a.sigma).to(DEV)
    opt = torch.optim.Adam(ctrl.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for it in range(a.steps):
        loss = pis_loss(ctrl, tgt, a.batch, a.T, a.sigma, s0=s0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 10.0)
        opt.step(); sch.step()
    return ctrl


def draw(ctrl, tgt, a, s0=0.0):
    xs = []
    for _ in range(a.n_eval // 4096):          # the score needs autograd, so no no_grad here
        x, _ = rollout(ctrl, tgt, 4096, a.T, a.sigma, need_cost=False, s0=s0)
        xs.append(x.detach())
    return torch.cat(xs)


ARMS = {  # label: (kind, lo, hi, hidden, layers, s0)
    'b-noscore': ('none', 0, 1, 256, 3, 0.0),
    'a-additive': ('add', 0, 1, 256, 3, 0.0),
    'c-feature': ('feat', 0, 1, 256, 3, 0.0),
    'd-noscore-big': ('none', 0, 1, 768, 5, 0.0),
    'e-covinit': ('none', 0, 1, 256, 3, 3.0),
    'learned[0,.5)': ('add', 0, .5, 256, 3, 0.0),
    'learned[.5,1)': ('add', .5, 1, 256, 3, 0.0),
    'learned[.9,1)': ('add', .9, 1, 256, 3, 0.0),
    'fixed[0,.5)': ('add_fixed', 0, .5, 256, 3, 0.0),
    'fixed[0,1)': ('add_fixed', 0, 1, 256, 3, 0.0),
    'fixed[.9,1)': ('add_fixed', .9, 1, 256, 3, 0.0),
    'fixed[.5,1)': ('add_fixed', .5, 1, 256, 3, 0.0),
    'fixed[.75,1)': ('add_fixed', .75, 1, 256, 3, 0.0),
    'fixed[0,.75)': ('add_fixed', 0, .75, 256, 3, 0.0),
    'learned[.75,1)': ('add', .75, 1, 256, 3, 0.0),
    'learned[0,.98)': ('add', 0, .98, 256, 3, 0.0),
}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='gmm')
    ap.add_argument('--d', type=int, default=16)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--m', type=int, default=5)
    ap.add_argument('--T', type=int, default=50)
    ap.add_argument('--sigma', type=float, default=2.0)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--n_eval', type=int, default=20480)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--arms', type=str, default=';'.join(ARMS))
    ap.add_argument('--save', action='store_true', help='store generated samples')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tgt = GMM(d=a.d, K=a.K, seed=0) if a.target == 'gmm' else ManyWell(d=a.d, m=a.m)
    metric = NearMetric(tgt)
    ref = tgt.sample(a.n_eval)
    res = {'args': vars(a), 'w_true': tgt.w.tolist(), 'r95': metric.r95.tolist(), 'runs': []}
    torch.manual_seed(1000 + a.seed)
    r = metric(tgt.sample(a.n_eval), ref); r.update(arm='exact target'); res['runs'].append(r)
    r = metric(a.sigma*torch.randn(a.n_eval, tgt.d, device=DEV), ref)   # zero drift, x0 = 0
    r.update(arm='reference process'); res['runs'].append(r)
    for lbl in a.arms.split(';'):
        kind, lo, hi, hidden, layers, s0 = ARMS[lbl]
        t0 = time.time()
        ctrl = train(tgt, kind, lo, hi, a.seed, a, hidden, layers, s0)
        xs = draw(ctrl, tgt, a, s0)
        r = metric(xs, ref)
        if a.save:
            torch.save(xs.cpu(), a.out.replace('.json', f'__{lbl}.pt'))
        r.update(arm=lbl, seed=a.seed, wall=time.time() - t0)
        res['runs'].append(r)
        json.dump(res, open(a.out, 'w'))
    for r in res['runs']:
        print(f"{r['arm']:18s} cov={r['modes_covered']:3d} ta={r['ta0.25']:3d} "
              f"near={r['near_cov']:3d} near_mass={r['near_mass']:.3f} full={r['near_cov_full']:3d}/{r['near_mass_full']:.3f} "
              f"L1={r['mode_w_l1']:.3f} ED={r['ed']:.3f}", flush=True)
    json.dump(res, open(a.out, 'w'))
    print('done', a.out)
