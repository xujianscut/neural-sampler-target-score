"""Regenerate the three paper figures from the files in results/.

    python make_figures.py      # -> fig_scatter.pdf, fig_gate.pdf, fig_scaling.pdf

Reads only what is already in results/; no GPU and no training required.
fig_samples.npz holds 2-D projections of evaluation samples (onto the two leading
directions of the mode means) that run_experiment.py wrote alongside the metrics.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')
load = lambda f: json.load(open(os.path.join(R, f)))
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8})


def cov(runs, key):
    """Mean mode coverage over seeds for one arm; None if the arm is absent."""
    v = [r[key]['modes_covered'] for r in runs if key in r]
    return float(np.mean(v)) if v else None


# --------------------------------------------------------------- Figure 1
def fig_scatter():
    z = np.load(os.path.join(R, 'fig_samples.npz'))
    panels = [('ref', 'exact target samples', None),
              ('a_additive', 'score on $[0,1)$', 8),
              ('win_050_100', 'score on $[0.5,1)$', 8),
              ('win_050_075', 'score on $[0.5,0.75)$', 5),
              ('win_090_100', 'score on $[0.9,1)$', 2),
              ('win_000_050', 'score on $[0,0.5)$', 2),
              ('b_noscore', 'no score', 2)]
    fig, axes = plt.subplots(1, len(panels), figsize=(13.5, 2.35), sharex=True, sharey=True)
    modes = z['modes']
    lim = np.abs(np.concatenate([z['ref'], modes])).max() * 1.12
    for ax, (k, title, n) in zip(axes, panels):
        x = z[k]
        ax.scatter(x[:, 0], x[:, 1], s=1.0, alpha=0.16, color='#3b6ea5',
                   linewidths=0, rasterized=True)
        ax.scatter(modes[:, 0], modes[:, 1], s=42, facecolors='none',
                   edgecolors='#c0392b', linewidths=1.1)
        ax.set_title(title)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
        for sp in ax.spines.values():
            sp.set_linewidth(0.6); sp.set_color('0.6')
        if n is not None:
            c = '#1a7a3c' if n >= 8 else ('#b8860b' if n >= 5 else '#c0392b')
            ax.set_xlabel(f'{n}/8 modes', color=c, fontweight='bold', labelpad=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, 'fig_scatter.pdf'), bbox_inches='tight')
    plt.close(fig)


# --------------------------------------------------------------- Figure 2
def fig_gate():
    gate, window = load('results_gate.json'), load('results_window.json')
    base = load('results_langparam.json')
    full, none = cov(base, 'a_additive'), cov(base, 'b_noscore')
    taus = sorted({float(k.split('_')[1]) for r in gate for k in r if k.startswith('late_')})

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 3.1))
    a.plot(taus, [cov(gate, f'late_{t:.2f}') for t in taus], 'o-', color='#1f6fb4',
           label=r'score on $[\tau, 1)$')
    a.plot(taus, [cov(gate, f'early_{t:.2f}') for t in taus], 's-', color='#d62728',
           label=r'score on $[0, \tau)$')
    a.axhline(full, ls='--', lw=1.0, color='0.3')
    a.axhline(none, ls=':', lw=1.0, color='0.3')
    a.text(0.985, full - 0.45, 'score everywhere', fontsize=7.5, color='0.4', ha='right')
    a.text(0.985, none + 0.20, 'no score', fontsize=7.5, color='0.4', ha='right')
    a.set_xlabel(r'gate cutoff $\tau$'); a.set_ylabel('modes covered (of 8)')
    a.set_ylim(0, 8.7); a.grid(alpha=0.25, lw=0.5)
    a.legend(frameon=True, framealpha=0.9, loc='center left')
    a.set_title('(a) gate sweep')

    # every window we ran, as a bar coloured by coverage
    bars = [((0.0, 1.0), full), ((0.0, 0.75), cov(gate, 'early_0.75')),
            ((0.5, 1.0), cov(gate, 'late_0.50'))]
    bars += [(tuple(float(v) for v in k.split('_')[1:3]), cov(window, k))
             for k in sorted({k for r in window for k in r if k.startswith('win_')})]
    bars += [((0.75, 1.0), cov(gate, 'late_0.75')), ((0.0, 0.5), cov(gate, 'early_0.50')),
             ((0.9, 1.0), cov(gate, 'late_0.90'))]
    seen, rows = set(), []
    for (lo, hi), c in bars:
        if c is None or (lo, hi) in seen:
            continue
        seen.add((lo, hi)); rows.append(((lo, hi), c))
    rows.sort(key=lambda r: -r[1])                       # best coverage on top
    for i, ((lo, hi), c) in enumerate(rows):
        y = len(rows) - 1 - i
        col = ('#2b3a8f' if c >= 8 else '#8fc7e8' if c >= 5 else
               '#f5c26b' if c > 2.5 else '#f0884b')
        b.barh(y, hi - lo, left=lo, height=0.62, color=col, edgecolor='0.35', lw=0.5)
        b.text(1.02, y, f'{c:g}/8', fontsize=7.5, va='center', transform=
               b.get_yaxis_transform())
    b.axvspan(0.5, 0.75, color='0.55', alpha=0.16, lw=0, zorder=0)
    b.text(0.625, len(rows) - 0.25, r'$t \approx [0.5, 0.75]$', fontsize=7.5,
           color='0.35', ha='center')
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([f'$[{lo:g}, {hi:g})$' for (lo, hi), _ in rows][::-1])
    b.set_xlim(0, 1); b.set_ylim(-0.7, len(rows) + 0.3)
    b.set_xlabel('trajectory time $t$')
    b.set_title('(b) which windows carry the signal')
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(HERE, 'fig_gate.pdf'), bbox_inches='tight')
    plt.close(fig)


# --------------------------------------------------------------- Figure 3
def fig_scaling():
    seps = [4.5, 6.0, 7.5, 9.0]
    colors = {4.5: '#2ca02c', 6.0: '#1f6fb4', 7.5: '#ff7f0e', 9.0: '#d62728'}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 3.1))
    brackets = {}
    for sep in seps:
        runs = []
        for f in (f'scale_sep{sep:g}.json', f'fine_sep{sep:g}.json'):
            if os.path.exists(os.path.join(R, f)):
                runs += load(f)
        ws = sorted({float(k.split('late_w')[1]) for r in runs for k in r if k.startswith('late_w')})
        mean, lo, hi = [], [], []
        for w in ws:
            v = [r[f'late_w{w:.3f}']['modes_covered'] for r in runs if f'late_w{w:.3f}' in r]
            mean.append(np.mean(v)); lo.append(min(v)); hi.append(max(v))
        # w = 1 is the score-everywhere arm: the window is the whole trajectory
        coarse = load(f'scale_sep{sep:g}.json')
        full = [r['a_additive']['modes_covered'] for r in coarse if 'a_additive' in r]
        ws.append(1.0); mean.append(np.mean(full)); lo.append(min(full)); hi.append(max(full))
        Reuc = sep * np.sqrt(2)                       # distance between adjacent mode means
        a.plot(ws, mean, 'o-', ms=3.5, lw=1.4, color=colors[sep],
               label=f'radius {sep:g} ($R = {Reuc:.1f}$)')
        a.fill_between(ws, lo, hi, color=colors[sep], alpha=0.18, lw=0)
        # score-free baseline, from the same two seeds the main table reports
        free = [r['b_noscore']['modes_covered'] for r in coarse if 'b_noscore' in r]
        a.axhline(np.mean(free), ls=':', lw=0.9, color=colors[sep])
        ok = [w for w, m in zip(ws, mean) if m >= 7.5]
        below = [w for w in ws if not ok or w < ok[0]]
        brackets[sep] = (max(below) if below else 0.0, ok[0] if ok else None)
    a.axhline(7.5, ls='--', lw=0.9, color='0.35')
    a.text(0.985, 0.885, r'threshold: mean $\geq 7.5/8$', fontsize=7.5, color='0.35',
           ha='right', va='top', transform=a.transAxes)
    a.set_xscale('log'); a.set_ylim(0, 8.7)
    a.set_xlabel('window width $w$ (score on $[1-w, 1)$)')
    a.set_ylabel('modes covered (of 8)')
    a.grid(alpha=0.25, lw=0.5); a.legend(frameon=True, framealpha=0.9, loc='upper left')
    a.set_title('(a) coverage vs window width (band = seed range)')

    for sep in seps:
        lo, hi = brackets[sep]
        x = sep ** 2
        top = hi if hi is not None else lo * 2.6
        b.fill_between([x * 0.94, x * 1.06], lo, top, color=colors[sep], alpha=0.35, lw=0)
        b.plot([x], [np.sqrt(lo * top)], 'o', color=colors[sep], ms=4.5)
    lo6, hi6 = brackets[6.0]
    k = np.sqrt(lo6 * hi6) / 36.0
    xs = np.logspace(np.log10(4.5 ** 2 * 0.8), np.log10(9 ** 2 * 1.25), 50)
    b.plot(xs, k * xs, 'k--', lw=1.1, label=r'$w_{\min} \propto R^2$, anchored at radius 6')
    b.annotate('unbounded above', xy=(81 * 0.93, brackets[9.0][0] * 1.6), xytext=(46, 2.15),
               fontsize=7.5, color='#d62728', ha='center',
               arrowprops=dict(arrowstyle='->', color='#d62728', lw=0.9))
    b.annotate('partially degenerate:\nscore-free covers 3/8', xy=(4.5 ** 2, brackets[4.5][0]),
               xytext=(33, 0.082), fontsize=7.5, color='#2ca02c', ha='center', va='bottom',
               arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=0.9))
    b.set_ylim(0.06, 3.2)
    b.set_xscale('log'); b.set_yscale('log')
    b.set_xlabel('$R^2$'); b.set_ylabel(r'$w_{\min}$')
    b.grid(alpha=0.25, lw=0.5, which='both')
    b.legend(frameon=True, framealpha=0.9, loc='upper left')
    b.set_title('(b) threshold against the predicted scaling')
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(HERE, 'fig_scaling.pdf'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    fig_scatter(); fig_gate(); fig_scaling()
    print('wrote fig_scatter.pdf, fig_gate.pdf, fig_scaling.pdf')
