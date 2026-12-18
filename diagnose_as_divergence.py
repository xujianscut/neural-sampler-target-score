"""Trace the divergence of the fixed-coefficient arm under Adjoint Sampling on Many-Well.

    python diagnose_as_divergence.py D T SEED     # e.g. 50 50 0

Prints, every 200 updates, the largest well and Gaussian coordinates of the terminal
samples, the fraction of non-finite samples and the largest regression target.
"""
import os, sys, math, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from types import SimpleNamespace
import extensions as R
from run_experiment import ManyWell, rollout
DEV=R.DEV
d=int(sys.argv[1]); T=int(sys.argv[2]); seed=int(sys.argv[3])
a=SimpleNamespace(sigma=2.0, lr=5e-4, steps=4000, refresh=4, batch=512, T=T, buf=40, n_eval=8192)
tgt=ManyWell(d=d, m=5)
torch.manual_seed(seed)
ctrl=R.Ctrl(d,"add_fixed",0,1,sigma=2.0).to(DEV)
opt=torch.optim.Adam(ctrl.parameters(), lr=a.lr); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps)
bx,by=[],[]
for it in range(a.steps):
    if it%a.refresh==0:
        x1,_=rollout(ctrl,tgt,a.batch,a.T,a.sigma,need_cost=False); x1=x1.detach()
        y=(a.sigma**2*tgt.grad_log_pi(x1)+x1).detach()
        bx.append(x1); by.append(y); bx,by=bx[-a.buf:],by[-a.buf:]
        BX,BY=torch.cat(bx),torch.cat(by)
        if it%200==0 or not torch.isfinite(x1).all():
            w=x1[:,:5]
            print(f"it {it} max|x_w| {w.abs().max().item():.2f} max|x_g| {x1[:,5:].abs().max().item():.2f} nonfinite {(~torch.isfinite(x1)).any(-1).float().mean().item():.3f} |y|max {BY.abs().max().item():.1f}", flush=True)
            if not torch.isfinite(x1).all(): break
    idx=torch.randint(0,BX.shape[0],(a.batch,),device=DEV); x1,y=BX[idx],BY[idx]
    t=torch.rand(a.batch,1,device=DEV)*(1-1e-3)
    xt=t*x1+a.sigma*torch.sqrt(t*(1-t))*torch.randn_like(x1)
    loss=((ctrl(xt,t,tgt)-y)**2).sum(-1).mean()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ctrl.parameters(),10.0); opt.step(); sch.step()
    if it%200==0: print(f"   loss {loss.item():.3g}", flush=True)
