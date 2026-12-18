"""
Isolating the role of the Langevin (target-score) term in a neural sampler.

All arms share one architecture family, one objective (PIS / controlled-SDE
Girsanov reverse KL on the path measure), one optimiser and one budget. They
differ only in whether and when the drift may see grad log pi(x):

  a_additive        u = NN1(x,t) + NN2(t) * grad log pi(x)     (additive score term)
  b_noscore         u = NN1(x,t)                               (same family, no score)
  c_feature         u = NN1([x, grad log pi(x)], t)            (score as input feature)
  d_noscore_big     b with a much larger network               (capacity control)
  e_noscore_covinit b from a mode-covering initialisation      (initialisation control)
  f_early           score active only for t <  0.5
  g_late            score active only for t >= 0.5

Sweeps (see sweeps/):
  --gate_sweep    score on [tau,1) and on [0,tau) across tau
  --window_sweep  score on an arbitrary window [lo,hi)
  --scale_sweep   window width vs mode separation R
  --feat_sweep    the same time-gating applied to the score as an input feature

Targets carry exact ground truth for evaluation only (never used in training):
  gmm  Gaussian mixture, d=16, K=8, known means and weights
  mw   Many-Well, d=16, m double-well coordinates -> 2^m modes, weights by quadrature
"""
import argparse, json, math, time
import torch
import torch.nn as nn

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
LOGC = 2.3456


class GMM:
    def __init__(self, d=16, K=8, sep=6.0, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.d, self.K = d, K
        w = torch.rand(K, generator=g) + 0.15
        self.w = (w/w.sum()).to(DEV)
        m = torch.randn(K, d, generator=g)
        self.mu = (sep*m/m.norm(dim=1, keepdim=True)).to(DEV)
        self.sd = (0.6 + 0.4*torch.rand(K, generator=g)).to(DEV)
        self.logw = self.w.log()

    def log_pi(self, x):
        z = (x[:, None, :] - self.mu[None])/self.sd[None, :, None]
        lp = (-0.5*(z**2).sum(-1) - self.d*self.sd.log()[None]
              - 0.5*self.d*math.log(2*math.pi))
        return torch.logsumexp(lp + self.logw[None], dim=1) + LOGC

    def grad_log_pi(self, x, clip=100.0):
        xx = x.detach().requires_grad_(True)
        g = torch.autograd.grad(self.log_pi(xx).sum(), xx)[0]
        n = g.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return g*torch.clamp(n, max=clip)/n

    @torch.no_grad()
    def sample(self, n):                                  # EVALUATION ONLY
        k = torch.multinomial(self.w, n, replacement=True)
        return self.mu[k] + self.sd[k][:, None]*torch.randn(n, self.d, device=DEV)

    @torch.no_grad()
    def mode_weights(self, x):
        k = ((x[:, None, :] - self.mu[None])**2).sum(-1).argmin(1)
        return torch.bincount(k, minlength=self.K).float()/x.shape[0]



class ManyWell:
    """E(x) = sum_{i<m}(x_i^4 - 6x_i^2 - 0.5x_i) + sum_{i>=m} 0.5 x_i^2.
    GEOMETRY IS DELIBERATELY DIFFERENT FROM THE GMM: modes sit along coordinate
    axes at |x_i| ~ 1.7 -- close to the origin where the PIS trajectory starts --
    instead of on a radius-6 sphere. If the early/late finding is an artefact of
    'modes are far from x_0', it must flip here.
    Ground truth stays exact: the energy separates, so mode weights and exact
    samples both reduce to a 1-D problem solved by quadrature / inverse CDF."""
    def __init__(self, d=16, m=5, grid=200001, lim=6.0, seed=0):
        self.d, self.m, self.K = d, m, 2**m
        g = torch.linspace(-lim, lim, grid, dtype=torch.float64)
        e = g**4 - 6*g**2 - 0.5*g
        w = torch.exp(-(e - e.min()))
        dx = (g[1]-g[0]).item()
        cdf = torch.cumsum(w, 0)*dx
        self.Zw = cdf[-1].clone()
        self._grid = g.to(DEV)
        self._cdf = (cdf/cdf[-1]).to(DEV)
        self.w_pos = float(((w*(g > 0)).sum()*dx / cdf[-1]).item())
        idx = torch.arange(self.K)
        bits = ((idx[:, None] >> torch.arange(m-1, -1, -1)[None]) & 1).float()
        lw = (bits*math.log(self.w_pos) + (1-bits)*math.log(1-self.w_pos)).sum(-1)
        self.w = lw.exp().to(DEV)                      # exact mode weights

    def log_pi(self, x):
        wv, gz = x[:, :self.m], x[:, self.m:]
        E = (wv**4 - 6*wv**2 - 0.5*wv).sum(-1) + 0.5*(gz**2).sum(-1)
        return -E + LOGC

    def grad_log_pi(self, x, clip=100.0):
        xx = x.detach().requires_grad_(True)
        gg = torch.autograd.grad(self.log_pi(xx).sum(), xx)[0]
        n = gg.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return gg*torch.clamp(n, max=clip)/n

    @torch.no_grad()
    def sample(self, n):                               # EVALUATION ONLY, exact
        u = torch.rand(n, self.m, device=DEV, dtype=torch.float64)
        j = torch.searchsorted(self._cdf.contiguous(), u.reshape(-1).contiguous())
        j = j.clamp(max=self._grid.numel()-1)
        xw = self._grid[j].reshape(n, self.m).float()
        xg = torch.randn(n, self.d - self.m, device=DEV)
        return torch.cat([xw, xg], -1)

    @torch.no_grad()
    def mode_weights(self, x):
        b = (x[:, :self.m] > 0).long()
        idx = torch.zeros(x.shape[0], dtype=torch.long, device=DEV)
        for jj in range(self.m):
            idx = idx*2 + b[:, jj]
        return torch.bincount(idx, minlength=self.K).float()/x.shape[0]


def temb(t, dim=32):
    """sinusoidal time embedding; t is (B,1) in [0,1]"""
    half = dim//2
    freqs = torch.exp(torch.linspace(0, math.log(1000.0), half, device=DEV))
    a = t*freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


def mlp(i, h, o, layers=3):
    m = [nn.Linear(i, h), nn.GELU()]
    for _ in range(layers-1):
        m += [nn.Linear(h, h), nn.GELU()]
    m += [nn.Linear(h, o)]
    net = nn.Sequential(*m)
    nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
    return net


class Control(nn.Module):
    """u(x,t) under four parameterisations that differ ONLY in how (or whether)
    the target score enters. Everything else -- family, depth, objective -- fixed."""
    def __init__(self, d, mode, hidden=256, layers=3, tdim=32,
                 gate_lo=0.0, gate_hi=1.0):
        super().__init__()
        self.mode, self.d, self.tdim = mode, d, tdim
        self.gate_lo, self.gate_hi = gate_lo, gate_hi
        if mode in ('c_feature', 'featwin'):
            self.net = mlp(2*d + tdim, hidden, d, layers)
        else:
            self.net = mlp(d + tdim, hidden, d, layers)
        if mode in ('a_additive', 'f_early', 'g_late', 'window'):
            self.gate = mlp(tdim, 64, d, 2)               # NN2(t), zero-init

    def forward(self, x, t, tgt):
        te = temb(t, self.tdim)
        if self.mode == 'c_feature':
            s = tgt.grad_log_pi(x)
            h = torch.cat([x, s, te], -1)
        elif self.mode == 'featwin':
            # score as an INPUT FEATURE, gated in time: controls for the objection
            # that the mid-trajectory window is a property of the additive gate
            # rather than of the score information itself.
            on = ((t >= self.gate_lo) & (t < self.gate_hi)).float()
            h = torch.cat([x, tgt.grad_log_pi(x)*on, te], -1)
        else:
            h = torch.cat([x, te], -1)
        u = self.net(h)
        if self.mode == 'window':
            # score active only while gate_lo <= t < gate_hi. Sweeping the window
            # measures WHEN the score is needed without touching sigma (changing
            # sigma would also change whether the uncontrolled reference can even
            # reach the modes -- a reachability confound, not dilution).
            on = ((t >= self.gate_lo) & (t < self.gate_hi)).float()
            if on.any():
                u = u + self.gate(te)*tgt.grad_log_pi(x)*on
            return u
        if self.mode in ('a_additive', 'f_early', 'g_late'):
            # H2 vs H3: expose the score only on part of the trajectory.
            #   f_early -> score available while t < 0.5  (reaching the modes)
            #   g_late  -> score available while t >= 0.5 (final refinement)
            if self.mode == 'a_additive':
                on = 1.0
            elif self.mode == 'f_early':
                on = (t < 0.5).float()
            else:
                on = (t >= 0.5).float()
            if not (isinstance(on, float) and on == 0.0):
                sc = tgt.grad_log_pi(x)
                u = u + self.gate(te)*sc*on
        return u


def rollout(ctrl, tgt, n, T, sigma, need_cost=True, s0=0.0):
    """dx = u dt + sigma dW.  x_0 = 0 (s0=0) or x_0 ~ N(0, s0^2 I) for the
    mode-covering-initialisation arm."""
    dt = 1.0/T
    x = (torch.zeros(n, tgt.d, device=DEV) if s0 == 0.0
         else s0*torch.randn(n, tgt.d, device=DEV))
    cost = torch.zeros(n, device=DEV)
    for k in range(T):
        t = torch.full((n, 1), k*dt, device=DEV)
        u = ctrl(x, t, tgt)
        if need_cost:
            cost = cost + (u**2).sum(-1)*dt/(2*sigma**2)
        x = x + u*dt + sigma*math.sqrt(dt)*torch.randn_like(x)
    return x, cost


def pis_loss(ctrl, tgt, n, T, sigma, s0=0.0):
    """Girsanov reverse KL: E[ int |u|^2/(2 s^2) dt - log pi(x_1) + log p_ref(x_1) ].
    Uncontrolled reference terminal law is N(0, s0^2 + sigma^2)."""
    x, cost = rollout(ctrl, tgt, n, T, sigma, s0=s0)
    v = s0**2 + sigma**2
    logref = (-0.5*(x**2).sum(-1)/v
              - 0.5*tgt.d*math.log(v) - 0.5*tgt.d*math.log(2*math.pi))
    return (cost - tgt.log_pi(x) + logref).mean()


@torch.no_grad()
def energy_distance(X, Y, n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = X[torch.randperm(X.shape[0], generator=g)[:n].to(X.device)]
    Y = Y[torch.randperm(Y.shape[0], generator=g)[:n].to(Y.device)]
    return (2*torch.cdist(X, Y).mean()
            - torch.cdist(X, X).mean() - torch.cdist(Y, Y).mean()).item()


def run_arm(mode, tgt, ref, a, seed, hidden, layers, s0=0.0, gate=(0.0, 1.0)):
    torch.manual_seed(seed)
    ctrl = Control(tgt.d, mode, hidden=hidden, layers=layers,
                   gate_lo=gate[0], gate_hi=gate[1]).to(DEV)
    npar = sum(p.numel() for p in ctrl.parameters())
    opt = torch.optim.Adam(ctrl.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for _ in range(a.steps):
        loss = pis_loss(ctrl, tgt, a.batch, a.T, a.sigma, s0=s0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 10.0)
        opt.step(); sch.step()
    xs = []
    for _ in range(max(1, a.n_eval//4096)):
        with torch.no_grad() if mode == 'b_noscore' else torch.enable_grad():
            x, _ = rollout(ctrl, tgt, 4096, a.T, a.sigma, need_cost=False, s0=s0)
        xs.append(x.detach())
    xs = torch.cat(xs)
    mw = tgt.mode_weights(xs)
    covered = int((mw > 0.01).sum().item())
    # TARGET-AWARE coverage: a mode counts as covered when the sampler gives it at
    # least a fraction c of its true weight. Unlike the fixed 1% rule this is
    # compatible with the ground truth -- exact target samples score K/K by
    # construction -- which the fixed rule is not when the true weights are skewed.
    tw = tgt.w if hasattr(tgt, 'w') else None
    cov_ta = {}
    if tw is not None:
        for c in (0.1, 0.25, 0.5):
            cov_ta['ta%.2f' % c] = int((mw >= c*tw).sum().item())
    out = {'ed': energy_distance(xs, ref),
           'mode_w_l1': (mw - tgt.w).abs().sum().item(),
           'modes_covered': covered, 'n_params': npar,
           'mode_w_hat': mw.tolist(), 'mode_w_true': tgt.w.tolist(),
           'final_loss': float(loss.item())}
    out.update(cov_ta)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--d', type=int, default=16)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--sep', type=float, default=6.0)
    ap.add_argument('--T', type=int, default=50)
    ap.add_argument('--sigma', type=float, default=2.0)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--big_hidden', type=int, default=768)
    ap.add_argument('--big_layers', type=int, default=5)
    ap.add_argument('--n_eval', type=int, default=20480)
    ap.add_argument('--cov_init', type=float, default=3.0)
    ap.add_argument('--target', type=str, default='gmm',
                    choices=['gmm', 'mw'])
    ap.add_argument('--m', type=int, default=5)
    ap.add_argument('--gate_sweep', action='store_true')
    ap.add_argument('--window_sweep', action='store_true')
    ap.add_argument('--scale_sweep', action='store_true')
    ap.add_argument('--widths', type=str, default='')
    ap.add_argument('--feat_sweep', action='store_true')
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--out', type=str, default='results_langparam.json')
    a = ap.parse_args()

    rows = []
    for s in range(a.seeds):
        tgt = (GMM(d=a.d, K=a.K, sep=a.sep, seed=0) if a.target == 'gmm'
               else ManyWell(d=a.d, m=a.m))
        ref = tgt.sample(a.n_eval)
        print(f'\n=== seed {s} | target={a.target} K={tgt.K} modes ===')
        res = {'seed': s}
        arms = ['a_additive', 'b_noscore', 'c_feature', 'd_noscore_big',
                'e_noscore_covinit', 'f_early', 'g_late']
        if a.gate_sweep:
            arms = ([('late_%.2f' % v, (v, 1.0)) for v in (0.5, 0.75, 0.9, 0.98)]
                    + [('early_%.2f' % v, (0.0, v)) for v in (0.5, 0.75, 0.9, 0.98)]
                    + ['a_additive', 'b_noscore'])
        if a.scale_sweep:
            wl = ([float(v) for v in a.widths.split(',')] if a.widths
                  else [0.02, 0.05, 0.10, 0.25, 0.50, 0.75])
            arms = ([('late_w%.3f' % w, (1.0-w, 1.0)) for w in wl]
                    + ['a_additive', 'b_noscore'])
        if a.feat_sweep:
            arms = ([('featwin_%.2f_%.2f' % (lo, hi), (lo, hi)) for lo, hi in
                     [(0.0, 1.0), (0.5, 1.0), (0.0, 0.5), (0.9, 1.0), (0.5, 0.75)]]
                    + ['c_feature', 'b_noscore'])
        if a.window_sweep:
            # Isolate the critical window directly: score ON only inside a short
            # interval. Every window containing [0.5,0.75] worked and every window
            # excluding it failed, so that interval ALONE should suffice.
            arms = [('win_%.2f_%.2f' % (lo, hi), (lo, hi)) for lo, hi in
                    [(0.50, 0.75), (0.55, 0.70), (0.60, 0.75), (0.40, 0.60),
                     (0.25, 0.50), (0.75, 0.90)]] + ['a_additive', 'b_noscore']
        for mode in arms:
            gate = (0.0, 1.0)
            if isinstance(mode, tuple):
                mode, gate = mode[0], mode[1]
                label, mode_run = mode, 'window'
            else:
                label, mode_run = mode, mode
            h, l = ((a.big_hidden, a.big_layers) if mode == 'd_noscore_big'
                    else (a.hidden, a.layers))
            m = ('b_noscore' if mode in ('d_noscore_big', 'e_noscore_covinit')
                 else mode)
            s0 = a.cov_init if mode == 'e_noscore_covinit' else 0.0
            if mode_run == 'window':
                m = 'featwin' if str(label).startswith('featwin') else 'window'
            t0 = time.time()
            r = run_arm(m, tgt, ref, a, s, h, l, s0=s0, gate=gate)
            r['wall'] = time.time()-t0
            res[label] = r
            print(f'  [{label:14s}] ED={r["ed"]:.4f}  mode-w L1={r["mode_w_l1"]:.4f}  '
                  f'modes={r["modes_covered"]}/{tgt.K}  params={r["n_params"]/1e3:.0f}k  '
                  f'({r["wall"]:.0f}s)')
        rows.append(res)
        json.dump(rows, open(a.out, 'w'), indent=1)
    print('\ndone', a.out)
