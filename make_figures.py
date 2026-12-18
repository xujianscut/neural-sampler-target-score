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
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')
load = lambda f: json.load(open(os.path.join(R, f)))
TW = 5.4                                    # text width of the manuscript, inches
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
GOOD, MID, BAD = '#1a7a3c', '#c98a0b', '#c0392b'
ccol = lambda n: GOOD if n >= 7.5 else (MID if n >= 4.5 else BAD)


def cov(runs, key):
    """Mean mode coverage over seeds for one arm; None if the arm is absent."""
    v = [r[key]['modes_covered'] for r in runs if key in r]
    return float(np.mean(v)) if v else None


# --------------------------------------------------------------- Figure 1
def fig_scatter():
    z = np.load(os.path.join(R, 'fig_samples.npz'))
    gate, window = load('results_gate.json'), load('results_window.json')
    base = load('results_langparam.json')

    def crange(runs, key):
        v = [r[key]['modes_covered'] for r in runs if key in r]
        assert v, key
        return min(v), max(v)

    rows = [((0.0, 1.0), crange(base, 'a_additive')),
            ((0.5, 1.0), crange(gate, 'late_0.50')),
            ((0.5, 0.75), crange(window, 'win_0.50_0.75')),
            ((0.9, 1.0), crange(gate, 'late_0.90')),
            ((0.0, 0.5), crange(gate, 'early_0.50')),
            (None, crange(base, 'b_noscore'))]
    lab = lambda c: (f'{c[0]}/8' if c[0] == c[1] else f'{c[0]}\u2013{c[1]}/8')
    fig = plt.figure(figsize=(TW, 2.65))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.25, 0.42, 1, 1], wspace=0.06, hspace=0.30,
                          left=0.115, right=0.995, top=0.86, bottom=0.15)
    a = fig.add_subplot(gs[:, 0])
    n = len(rows)
    for i, (win, c) in enumerate(rows):
        y = n - 1 - i
        a.barh(y, 1.0, left=0, height=0.56, color='0.92', lw=0)
        if win is not None:
            a.barh(y, win[1] - win[0], left=win[0], height=0.56, color=ccol(c[1]), lw=0)
        a.text(1.05, y, lab(c), va='center', ha='left', fontsize=8.5,
               color=ccol(c[1]), fontweight='bold', clip_on=False)
    a.set_yticks(range(n))
    a.set_yticklabels([('none' if w is None else f'$[{w[0]:g},{w[1]:g})$')
                       for w, _ in rows][::-1])
    a.set_xlim(0, 1); a.set_ylim(-0.6, n - 0.4)
    a.set_xticks([0, 0.5, 1]); a.set_xticklabels(['0', '0.5', '1'])
    a.set_xlabel('trajectory time $t$')
    a.spines['left'].set_visible(False); a.tick_params(axis='y', length=0)
    a.set_title('(a) score active on', loc='left', pad=8)
    a.text(1.05, n - 0.42, 'modes', ha='left', va='bottom', fontsize=7.5, color='0.4',
           clip_on=False)

    modes = z['modes']
    lim = np.abs(np.concatenate([z['ref'], modes])).max() * 1.05
    panels = [('ref', 'exact samples', None), ('win_050_100', '$[0.5,1)$', rows[1][1]),
              ('win_090_100', '$[0.9,1)$', rows[3][1]), ('win_000_050', '$[0,0.5)$', rows[4][1])]
    axs = []
    for k, (key, title, c) in enumerate(panels):
        ax = fig.add_subplot(gs[k // 2, 2 + k % 2]); axs.append(ax)
        x = z[key]
        ax.scatter(x[:, 0], x[:, 1], s=1.2, alpha=0.22, color='#3b6ea5', lw=0, rasterized=True)
        ax.scatter(modes[:, 0], modes[:, 1], s=26, facecolors='none', edgecolors=BAD, lw=1.0)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color('0.6')
        ax.set_title(title if c is None else f'{title}: {lab(c)}', fontsize=8.5, pad=2.5,
                     color='0.15' if c is None else ccol(c[1]))
    x0 = axs[0].get_position().x0
    fig.text(x0, 0.955, '(b) samples (2-D projection)', fontsize=9, ha='left')
    fig.savefig(os.path.join(HERE, 'fig_scatter.pdf'))
    plt.close(fig)


# --------------------------------------------------------------- Figure 2
def fig_gate():
    gate, window = load('results_gate.json'), load('results_window.json')
    base = load('results_langparam.json')
    full, none = cov(base, 'a_additive'), cov(base, 'b_noscore')
    taus = sorted({float(k.split('_')[1]) for r in gate for k in r if k.startswith('late_')})

    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 2.9), gridspec_kw={'width_ratios': [1, 1.05]})
    a.plot(taus, [cov(gate, f'late_{t:.2f}') for t in taus], 'o-', color='#1f6fb4',
           label=r'score on $[\tau, 1)$')
    a.plot(taus, [cov(gate, f'early_{t:.2f}') for t in taus], 's-', color='#d62728',
           label=r'score on $[0, \tau)$')
    a.axhline(full, ls='--', lw=1.0, color='0.3')
    a.axhline(none, ls=':', lw=1.0, color='0.3')
    a.text(0.985, full - 0.55, 'score everywhere', fontsize=7, color='0.4', ha='right')
    a.text(0.985, none + 0.25, 'no score', fontsize=7, color='0.4', ha='right')
    a.set_xlabel(r'gate cutoff $\tau$'); a.set_ylabel('modes covered (of 8)')
    a.set_ylim(0, 8.7); a.grid(alpha=0.25, lw=0.5)
    a.legend(frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.55), handlelength=1.6)
    a.set_title('(a) gate sweep', loc='left')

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
        b.text(1.02, y, f'{c:g}', fontsize=7, va='center', transform=
               b.get_yaxis_transform())
    b.axvspan(0.5, 0.75, color='0.55', alpha=0.16, lw=0, zorder=0)
    b.text(0.625, len(rows) - 0.25, r'$t \approx [0.5, 0.75]$', fontsize=7,
           color='0.35', ha='center')
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([f'$[{lo:g}, {hi:g})$' for (lo, hi), _ in rows][::-1])
    b.set_xlim(0, 1); b.set_ylim(-0.7, len(rows) + 0.3)
    b.set_xlabel('trajectory time $t$')
    b.set_title('(b) every window: mean modes of 8', loc='left')
    b.tick_params(axis='y', labelsize=7, length=0); b.spines['left'].set_visible(False)
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(HERE, 'fig_gate.pdf'), bbox_inches='tight')
    plt.close(fig)


# --------------------------------------------------------------- Figure 3
def fig_scaling():
    seps = [4.5, 6.0, 7.5, 9.0]
    colors = {4.5: '#2ca02c', 6.0: '#1f6fb4', 7.5: '#ff7f0e', 9.0: '#d62728'}
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 2.75))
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
               label=f'radius {sep:g}')
        a.fill_between(ws, lo, hi, color=colors[sep], alpha=0.18, lw=0)
        # score-free baseline, from the same two seeds the main table reports
        free = [r['b_noscore']['modes_covered'] for r in coarse if 'b_noscore' in r]
        a.axhline(np.mean(free), ls=':', lw=0.9, color=colors[sep])
        ok = [w for w, m in zip(ws, mean) if m >= 7.5]
        below = [w for w in ws if not ok or w < ok[0]]
        brackets[sep] = (max(below) if below else 0.0, ok[0] if ok else None)
    a.axhline(7.5, ls='--', lw=0.9, color='0.35')
    a.text(0.02, 7.62, r'threshold $7.5/8$', fontsize=6.5, color='0.35', ha='left', va='bottom')
    a.set_xscale('log'); a.set_ylim(0, 8.7)
    a.set_xlabel('width $w$ of the window $[1-w,1)$')
    a.set_ylabel('modes covered (of 8)')
    a.grid(alpha=0.25, lw=0.5)
    a.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.9), fontsize=6.5, handlelength=1.2)
    a.set_xticks([0.02, 0.05, 0.1, 0.25, 0.5, 1]); a.set_xticklabels(['0.02', '0.05', '0.1', '0.25', '0.5', '1'])
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_title('(a) coverage vs window width', loc='left')

    for sep in seps:
        lo, hi = brackets[sep]
        x = sep ** 2
        top = hi if hi is not None else lo * 2.6
        b.fill_between([x * 0.94, x * 1.06], lo, top, color=colors[sep], alpha=0.35, lw=0)
        b.plot([x], [np.sqrt(lo * top)], 'o', color=colors[sep], ms=4.5)
    lo6, hi6 = brackets[6.0]
    k = np.sqrt(lo6 * hi6) / 36.0
    xs = np.logspace(np.log10(4.5 ** 2 * 0.8), np.log10(9 ** 2 * 1.25), 50)
    b.plot(xs, k * xs, 'k--', lw=1.1, label=r'$\propto R^2$ reference')
    b.annotate('open above', xy=(81 * 0.93, brackets[9.0][0] * 1.6), xytext=(45, 2.0),
               fontsize=6.5, color='#d62728', ha='center',
               arrowprops=dict(arrowstyle='->', color='#d62728', lw=0.9))
    b.annotate('score-free\ncovers 3/8', xy=(4.5 ** 2, brackets[4.5][0]),
               xytext=(36, 0.075), fontsize=6.5, color='#2ca02c', ha='center', va='bottom',
               arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=0.9))
    b.set_ylim(0.06, 3.2)
    b.set_xscale('log'); b.set_yscale('log')
    b.set_xlabel('$R^2$'); b.set_ylabel(r'$w_{\min}$')
    b.grid(alpha=0.25, lw=0.5, which='both')
    b.legend(frameon=False, loc='lower right', fontsize=6.5)
    b.set_xticks([20, 30, 40, 60, 80]); b.set_xticklabels(['20', '30', '40', '60', '80'])
    b.set_yticks([0.1, 0.2, 0.5, 1, 2]); b.set_yticklabels(['0.1', '0.2', '0.5', '1', '2'])
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.set_title('(b) bracketed threshold', loc='left')
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(HERE, 'fig_scaling.pdf'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    fig_scatter(); fig_gate(); fig_scaling()
    print('wrote fig_scatter.pdf, fig_gate.pdf, fig_scaling.pdf')
