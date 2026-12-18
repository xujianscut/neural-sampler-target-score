"""Experiments beyond the isolation study of run_experiment.py.

Reuses the targets, network blocks, rollout and PIS loss of run_experiment.py.

--exp gatediag : learned NN2(t) magnitude per step and the score share of the drift, per
                 window, plus the bias-initialised and fixed-coefficient controls.
--exp dim      : GMM at higher dimension / more modes, core arms and windows.
--exp mwgate   : full window sweep on Many-Well.
--exp spec     : PIS with arbitrary arms given as kind:lo:hi[:coef] (fixed coefficient etc.).
--exp adjoint  : the core arms under Adjoint Sampling (regression on the terminal score, no
                 backpropagation through the SDE); --exp adjspec takes --spec arms.
--exp fs       : Flow Sampling (Euclidean form of Alg. 1 of Havens, Karrer and Shaul).
--exp bms      : Bridge Matching Sampler, with damping strength --eta (0 = undamped).
"""
import os, sys, argparse, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn
import run_experiment as L
from run_experiment import GMM, ManyWell, temb, mlp, rollout, pis_loss, energy_distance

DEV = L.DEV


class Ctrl(nn.Module):
    """u = NN1([x, (s*on)?], te) + g(t) * s * on.
    kind: 'none' | 'add' (learned gate, zero init) | 'add_init' (learned gate, bias init sigma^2)
          | 'add_fixed' (fixed coefficient sigma^2, no gate params) | 'feat' (score as input)."""
    def __init__(self, d, kind, lo=0.0, hi=1.0, hidden=256, layers=3, tdim=32, sigma=2.0, coef=None):
        super().__init__()
        self.kind, self.lo, self.hi, self.tdim, self.sigma = kind, lo, hi, tdim, sigma
        self.coef = sigma**2 if coef is None else coef
        self.net = mlp((2*d if kind == 'feat' else d) + tdim, hidden, d, layers)
        if kind in ('add', 'add_init'):
            self.gate = mlp(tdim, 64, d, 2)
            if kind == 'add_init':
                nn.init.constant_(self.gate[-1].bias, sigma**2)

    def on(self, t):
        return ((t >= self.lo) & (t < self.hi)).float()

    def parts(self, x, t, tgt):
        te = temb(t, self.tdim)
        on = self.on(t)
        if self.kind == 'none':
            return self.net(torch.cat([x, te], -1)), None
        s = tgt.grad_log_pi(x)
        if self.kind == 'feat':
            return self.net(torch.cat([x, s*on, te], -1)), None
        g = self.gate(te) if self.kind != 'add_fixed' else torch.full_like(x, self.coef)
        return self.net(torch.cat([x, te], -1)), g*s*on

    def forward(self, x, t, tgt):
        u1, u2 = self.parts(x, t, tgt)
        return u1 if u2 is None else u1 + u2


def evaluate(ctrl, tgt, ref, a, s0=0.0, near=None):
    xs = []
    for _ in range(max(1, a.n_eval//4096)):
        if hasattr(ctrl, '_fs_gamma'):
            x = fs_rollout(ctrl, tgt, 4096, a.T, ctrl._fs_gamma)
        elif hasattr(ctrl, '_bms'):
            x = bms_rollout(ctrl, tgt, 4096, a.T)
        else:
            x, _ = rollout(ctrl, tgt, 4096, a.T, a.sigma, need_cost=False, s0=s0)
        xs.append(x.detach())
    xs = torch.cat(xs)
    mw = tgt.mode_weights(xs)
    out = {'modes_covered': int((mw > 0.01).sum()), 'mode_w_l1': (mw-tgt.w).abs().sum().item(),
           'ed': energy_distance(xs, ref), 'mode_w_hat': mw.tolist()}
    for c in (0.1, 0.25, 0.5):
        out['ta%.2f' % c] = int((mw >= c*tgt.w).sum())
    if hasattr(tgt, 'extra'):
        out.update(tgt.extra(xs, ref))
    out['nonfinite'] = int((~torch.isfinite(xs).all(-1)).sum())
    if near is not None:     # distance-aware coverage (nearcov.NearMetric)
        nm = near(xs, ref)
        out.update({k: v for k, v in nm.items() if k.startswith('near') or k == 'n_finite'})
        out['_xs'] = xs.cpu()
    return out


def gate_profile(ctrl, tgt, a, n=2048):
    """per-step mean |NN2(t)| and ||score part|| / ||NN1 part|| along on-policy rollouts."""
    dt = 1.0/a.T
    x = torch.zeros(n, tgt.d, device=DEV)
    prof = []
    for k in range(a.T):
        t = torch.full((n, 1), k*dt, device=DEV)
        u1, u2 = ctrl.parts(x, t, tgt)
        te = temb(t[:1], ctrl.tdim)
        gabs = (ctrl.gate(te).abs().mean().item() if hasattr(ctrl, 'gate')
                else (ctrl.coef if ctrl.kind == 'add_fixed' else 0.0))
        n1 = u1.norm(dim=-1).mean().item()
        n2 = 0.0 if u2 is None else u2.norm(dim=-1).mean().item()
        prof.append({'t': k*dt, 'gate_abs': gabs, 'nn1': n1, 'score_part': n2})
        u = u1 if u2 is None else u1 + u2
        x = (x + u*dt + a.sigma*math.sqrt(dt)*torch.randn_like(x)).detach()
    return prof


def gate_window_mag(ctrl, a):
    if not hasattr(ctrl, 'gate'):
        return None
    ts = torch.tensor([[k/a.T] for k in range(a.T)], device=DEV)
    on = ctrl.on(ts)
    with torch.no_grad():
        g = ctrl.gate(temb(ts, ctrl.tdim)).abs().mean(-1, keepdim=True)
    return (g*on).sum().item()/max(on.sum().item(), 1.0)


def train_pis(kind, lo, hi, tgt, a, seed, track=False, coef=None):
    torch.manual_seed(seed)
    ctrl = Ctrl(tgt.d, kind, lo, hi, sigma=a.sigma, coef=coef).to(DEV)
    opt = torch.optim.Adam(ctrl.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    traj = []
    loss = torch.tensor(0.)
    for it in range(a.steps):
        if track and (it in (0, 25, 50, 100, 200, 400, 800, 1200) or (a.dense_track and it % 20 == 0)):
            xe, _ = rollout(ctrl, tgt, 4096, a.T, a.sigma, need_cost=False)
            mwt = tgt.mode_weights(xe.detach())
            traj.append({'it': it, 'gate_win': gate_window_mag(ctrl, a),
                         'modes': int((mwt > 0.01).sum()), 'loss': float(loss.item()) if it else None,
                         'mw': mwt.tolist()})
        loss = pis_loss(ctrl, tgt, a.batch, a.T, a.sigma)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 10.0)
        opt.step(); sch.step()
    if track:
        traj.append({'it': a.steps, 'gate_win': gate_window_mag(ctrl, a)})
    return ctrl, float(loss.item()), traj


def train_adjoint(kind, lo, hi, tgt, a, seed, coef=None):
    """Adjoint Sampling (Havens et al. 2025) with a Dirac start and Brownian reference
    dX = u dt + sigma dW. Lean adjoint is constant, so the regression target at the bridge point
    X_t = t X1 + sigma sqrt(t(1-t)) eps is u*(X_t,t) <- sigma^2 grad log(pi/p_ref)(X1)
    = sigma^2 grad log pi(X1) + X1. Samples X1 come from the current model (no gradient)."""
    torch.manual_seed(seed)
    ctrl = Ctrl(tgt.d, kind, lo, hi, sigma=a.sigma, coef=coef).to(DEV)
    opt = torch.optim.Adam(ctrl.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    buf_x, buf_y = [], []
    for it in range(a.steps):
        if it % a.refresh == 0:
            with torch.no_grad() if kind == 'none' else torch.enable_grad():
                x1, _ = rollout(ctrl, tgt, a.batch, a.T, a.sigma, need_cost=False)
            x1 = x1.detach()
            y = (a.sigma**2*tgt.grad_log_pi(x1) + x1).detach()
            buf_x.append(x1); buf_y.append(y)
            buf_x, buf_y = buf_x[-a.buf:], buf_y[-a.buf:]
            BX, BY = torch.cat(buf_x), torch.cat(buf_y)
        idx = torch.randint(0, BX.shape[0], (a.batch,), device=DEV)
        x1, y = BX[idx], BY[idx]
        t = torch.rand(a.batch, 1, device=DEV)*(1-1e-3)
        xt = t*x1 + a.sigma*torch.sqrt(t*(1-t))*torch.randn_like(x1)
        loss = ((ctrl(xt, t, tgt) - y)**2).sum(-1).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 10.0)
        opt.step(); sch.step()
    return ctrl, float(loss.item()), []



# ---------------------------------------------------------------------------
# Flow Sampling (Havens, Karrer, Shaul 2026), Euclidean form of their Alg. 1:
# source X0 ~ N(0, I); generation dX = u dt + sqrt(2 gamma t) dW, t: 0 -> 1;
# regression at X_t = (1-t) X0 + t X1 onto  X1 - X0 + gamma * grad log pi(X1),
# with X1 from the current model (replay buffer) and a fresh X0;
# gamma adaptive (their Eq. 49, c=1): gamma = 1/sqrt(E_buffer ||grad log pi(X1)||^2).
# ---------------------------------------------------------------------------
def fs_rollout(ctrl, tgt, n, T, gamma):
    dt = 1.0/T
    x = torch.randn(n, tgt.d, device=DEV)
    for k in range(T):
        t = torch.full((n, 1), k*dt, device=DEV)
        u = ctrl(x, t, tgt)
        x = (x + u*dt + math.sqrt(2*gamma*(k*dt)*dt)*torch.randn_like(x)).detach()
    return x


def train_flowsampling(kind, lo, hi, tgt, a, seed, coef=None):
    torch.manual_seed(seed)
    ctrl = Ctrl(tgt.d, kind, lo, hi, sigma=a.sigma, coef=coef).to(DEV)
    opt = torch.optim.Adam(ctrl.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    bx, bs = [], []
    gamma = 0.1
    for it in range(a.steps):
        if it % a.refresh == 0:
            with torch.no_grad() if kind == 'none' else torch.enable_grad():
                x1 = fs_rollout(ctrl, tgt, a.batch, a.T, gamma)
            s1 = tgt.grad_log_pi(x1).detach()
            bx.append(x1); bs.append(s1); bx, bs = bx[-a.buf:], bs[-a.buf:]
            BX, BS = torch.cat(bx), torch.cat(bs)
            gamma = float(1.0/torch.sqrt((BS**2).sum(-1).mean() + 1e-8))
            if kind == 'add_fixed' and coef is None:
                ctrl.coef = gamma            # terminal-time coefficient of this process
        idx = torch.randint(0, BX.shape[0], (a.batch,), device=DEV)
        x1, s1 = BX[idx], BS[idx]
        x0 = torch.randn_like(x1)
        t = torch.rand(a.batch, 1, device=DEV)
        xt = (1-t)*x0 + t*x1
        y = x1 - x0 + gamma*s1
        loss = ((ctrl(xt, t, tgt) - y)**2).sum(-1).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 10.0)
        opt.step(); sch.step()
    ctrl._fs_gamma = gamma
    return ctrl, float(loss.item()), [{'gamma': gamma}]


# ---------------------------------------------------------------------------
# Bridge Matching Sampler, following the official implementation
# (github.com/DenisBless/BridgeMatchingSampler, experiment/train.py, process/sde.py):
# prior X0 ~ N(0, s^2 I) (s=1); zero-drift reference with EDM diffusion g(t)
# (sigma_min=1e-3, sigma_max=6, rho=3, as in their config); controlled SDE
# dX = g(t)^2 u(X,t) dt + g(t) dW. Independent coupling: X1 simulated from a prior
# sample, paired with a FRESH prior sample X0'. Bridge X_t ~ N((1-g_t)X0' + g_t X1,
# g_t(1-g_t) kappa_1), g_t = kappa(t)/kappa(1). Target ("nelson"):
#   g_t (-X0'/s^2 + grad log pi(X1)) - (X0' - X1)/kappa_1.
# Damping: + eta ||u - u_prev||^2, u_prev snapshotted every a.snap_epochs epochs.
# ---------------------------------------------------------------------------
import copy
EDM_SMIN, EDM_SMAX, EDM_RHO = 1e-3, 6.0, 3.0

def edm_g(t):
    return ((1-t)*EDM_SMAX**(1/EDM_RHO) + t*EDM_SMIN**(1/EDM_RHO))**EDM_RHO

def edm_kappa(t):
    return ((EDM_SMAX**(2+1/EDM_RHO) - edm_g(t)**(2+1/EDM_RHO))
            / ((EDM_SMAX**(1/EDM_RHO) - EDM_SMIN**(1/EDM_RHO))*(2*EDM_RHO+1)))

def bms_rollout(ctrl, tgt, n, T):
    dt = 1.0/T
    x = torch.randn(n, tgt.d, device=DEV)
    for k in range(T):
        tk = k*dt
        t = torch.full((n, 1), tk, device=DEV)
        g = edm_g(tk)
        u = ctrl(x, t, tgt)
        x = (x + g*g*u*dt + g*math.sqrt(dt)*torch.randn_like(x)).detach()
    return x


def train_bms(kind, lo, hi, tgt, a, seed, coef=None):
    torch.manual_seed(seed)
    if kind == 'add_fixed' and coef is None:
        coef = 1.0       # coefficient of grad log pi in the target at t -> 1
    ctrl = Ctrl(tgt.d, kind, lo, hi, sigma=a.sigma, coef=coef).to(DEV)
    opt = torch.optim.Adam(ctrl.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    k1 = edm_kappa(1.0)
    B0, B1, BS = [], [], []
    prev = None
    epoch = 0
    for it in range(a.steps):
        if it % a.inner == 0:                       # new epoch
            if epoch % a.snap_epochs == 0:
                prev = copy.deepcopy(ctrl).eval()
                for p_ in prev.parameters():
                    p_.requires_grad_(False)
            for _ in range(a.new_rollouts):
                with torch.no_grad() if kind == 'none' else torch.enable_grad():
                    x1 = bms_rollout(ctrl, tgt, a.batch, a.T)
                x0 = torch.randn_like(x1)           # independent coupling
                B0.append(x0); B1.append(x1); BS.append(tgt.grad_log_pi(x1).detach())
            B0, B1, BS = B0[-a.buf:], B1[-a.buf:], BS[-a.buf:]
            X0, X1, S1 = torch.cat(B0), torch.cat(B1), torch.cat(BS)
            epoch += 1
        idx = torch.randint(0, X0.shape[0], (a.batch,), device=DEV)
        x0, x1, s1 = X0[idx], X1[idx], S1[idx]
        t = torch.rand(a.batch, 1, device=DEV)
        gt = edm_kappa(t)/k1
        xt = (1-gt)*x0 + gt*x1 + torch.sqrt(gt*(1-gt)*k1 + 1e-10)*torch.randn_like(x0)
        y = gt*(-x0 + s1) - (x0 - x1)/k1
        u = ctrl(xt, t, tgt)
        loss = ((u - y)**2).sum(-1).mean()
        if a.eta > 0:
            with torch.enable_grad() if kind != 'none' else torch.no_grad():
                up = prev(xt, t, tgt).detach()
            loss = loss + a.eta*((u - up)**2).sum(-1).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 10.0)
        opt.step(); sch.step()
    ctrl._bms = True
    return ctrl, float(loss.item()), []

CORE = [('b-noscore', 'none', 0, 1), ('a-additive', 'add', 0, 1), ('c-feature', 'feat', 0, 1),
        ('win[0,.5)', 'add', 0, .5), ('win[.5,1)', 'add', .5, 1), ('win[.9,1)', 'add', .9, 1),
        ('win[0,.75)', 'add', 0, .75)]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True)
    ap.add_argument('--target', default='gmm')
    ap.add_argument('--d', type=int, default=16)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--sep', type=float, default=6.0)
    ap.add_argument('--m', type=int, default=5)
    ap.add_argument('--T', type=int, default=50)
    ap.add_argument('--sigma', type=float, default=2.0)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--n_eval', type=int, default=20480)
    ap.add_argument('--seeds', type=str, default='0,1')
    ap.add_argument('--refresh', type=int, default=4)
    ap.add_argument('--buf', type=int, default=40)
    ap.add_argument('--arms', type=str, default='')
    ap.add_argument('--dense_track', action='store_true')
    ap.add_argument('--eta', type=float, default=0.0)
    ap.add_argument('--inner', type=int, default=50)
    ap.add_argument('--new_rollouts', type=int, default=4)
    ap.add_argument('--snap_epochs', type=int, default=5)
    ap.add_argument('--spec', type=str, default='', help='kind:lo:hi[:coef];... (exp=spec)')
    ap.add_argument('--near', action='store_true', help='also report near-mode coverage')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    tgt = GMM(d=a.d, K=a.K, sep=a.sep, seed=0) if a.target == 'gmm' else ManyWell(d=a.d, m=a.m)
    ref = tgt.sample(a.n_eval)
    near = None
    if a.near:
        from nearcov import NearMetric
        near = NearMetric(tgt)
    if a.exp == 'gatediag':
        arms = [(f'{k}:{lbl}', k, lo, hi) for k in ('add', 'add_init', 'add_fixed')
                for lbl, lo, hi in [('full', 0, 1), ('[0,.5)', 0, .5), ('[.5,1)', .5, 1), ('[.9,1)', .9, 1)]]
        arms = [('b-noscore', 'none', 0, 1)] + arms
    elif a.exp == 'mwgate':
        arms = ([('b-noscore', 'none', 0, 1), ('a-additive', 'add', 0, 1)]
                + [(f'win[{v},1)', 'add', v, 1) for v in (.5, .75, .9, .98)]
                + [(f'win[0,{v})', 'add', 0, v) for v in (.5, .75, .9, .98)]
                + [(f'win[{lo},{hi})', 'add', lo, hi) for lo, hi in
                   [(.5, .75), (.25, .5), (.75, .9), (.4, .6)]])
    elif a.exp == 'adjoint':
        arms = CORE + [('featwin[0,.5)', 'feat', 0, .5), ('featwin[.5,1)', 'feat', .5, 1)]
    elif a.exp in ('fs', 'bms'):
        arms = CORE + [('fixed[0,1)', 'add_fixed', 0, 1), ('fixed[0,.5)', 'add_fixed', 0, .5),
                       ('fixed[.9,1)', 'add_fixed', .9, 1)]
    elif a.exp in ('spec', 'adjspec'):
        arms = []
        for it in a.spec.split(';'):
            f = it.split(':')
            c = float(f[3]) if len(f) > 3 else None
            arms.append((it, f[0], float(f[1]), float(f[2]), c))
    else:
        arms = CORE
    arms = [r if len(r) == 5 else r + (None,) for r in arms]
    if a.arms:
        keep = a.arms.split(';')
        arms = [r for r in arms if r[0] in keep]
    results = {'args': vars(a), 'w_true': tgt.w.tolist(), 'runs': []}
    for s in [int(v) for v in a.seeds.split(',')]:
        for lbl, kind, lo, hi, coef in arms:
            t0 = time.time()
            if a.exp in ('adjoint', 'adjspec'):
                ctrl, fl, traj = train_adjoint(kind, lo, hi, tgt, a, s, coef=coef)
            elif a.exp == 'fs':
                ctrl, fl, traj = train_flowsampling(kind, lo, hi, tgt, a, s, coef=coef)
            elif a.exp == 'bms':
                ctrl, fl, traj = train_bms(kind, lo, hi, tgt, a, s, coef=coef)
            else:
                ctrl, fl, traj = train_pis(kind, lo, hi, tgt, a, s, track=(a.exp in ('gatediag', 'spec')), coef=coef)
            r = evaluate(ctrl, tgt, ref, a, near=near)
            xs = r.pop('_xs', None)
            if xs is not None:
                torch.save(xs, a.out.replace('.json', f'__s{s}_{lbl}.pt'))
            r.update(arm=lbl, kind=kind, lo=lo, hi=hi, seed=s, final_loss=fl, wall=time.time()-t0,
                     train_traj=traj)
            if a.exp in ('gatediag', 'spec'):
                r['profile'] = gate_profile(ctrl, tgt, a)
            results['runs'].append(r)
            print(f'[s{s}] {lbl:22s} modes={r["modes_covered"]}/{tgt.K} ta.25={r["ta0.25"]} '
                  f'L1={r["mode_w_l1"]:.4f} ED={r["ed"]:.3f} near={r.get("near_cov", "-")}/{r.get("near_mass", float("nan")):.3f} ({r["wall"]:.0f}s)', flush=True)
            json.dump(results, open(a.out, 'w'))
    print('done', a.out)
