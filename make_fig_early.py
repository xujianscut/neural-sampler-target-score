"""Regenerate Figure 2 (the learned coefficient is switched off early in training).

    python make_fig_early.py     # reads ext/res/track_s*.json, writes fig_early.pdf

(a) mean |NN2(t)| over the window in which the score is active, during training;
(b) mode coverage during training. GMM, two seeds per arm.
"""
import glob, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
files = sorted(glob.glob(os.path.join(HERE, 'ext', 'res', 'track_s*.json')))
assert files, 'no ext/res/track_s*.json found'
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
TW = 5.4                                    # text width of the manuscript, inches
STYLE = {  # spec -> (label, colour, linestyle, shown in panel a)
    'add:0:1':         ('learned, $[0,1)$',        '#2066a8', '-',  True),
    'add:0.5:1':       ('learned, $[0.5,1)$',      '#2a9d8f', '-',  True),
    'add:0:0.5':       ('learned, $[0,0.5)$',      '#c8553d', '-',  True),
    'add_fixed:0:0.5': ('fixed $\\sigma^2$, $[0,0.5)$', '#c8553d', '--', False),
    'none:0:1':        ('no score',                '#888888', ':',  False),
}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TW, 2.55))
seen = set()
for f in files:
    R = json.load(open(f))
    assert R['args']['dense_track'], f
    for r in R['runs']:
        lbl, c, ls, in_a = STYLE[r['arm']]
        tr = [p for p in r['train_traj'] if 'modes' in p]
        its = [p['it'] for p in tr]
        kw = dict(color=c, ls=ls, lw=1.4, label=None if r['arm'] in seen else lbl)
        if in_a:
            ax1.plot(its, [p['gate_win'] for p in tr], **kw)
        ax2.plot(its, [p['modes'] for p in tr], **kw)
        seen.add(r['arm'])
for ax in (ax1, ax2):
    ax.set_xscale('symlog', linthresh=100)
    ax.set_xlim(0, max(its))
    ax.axvline(100, color='#bbbbbb', lw=0.6)
    ax.set_xlabel('update')
ax1.set_ylabel('mean $|\\mathrm{NN}_2(t)|$ in window'); ax1.set_title('(a) learned coefficient', loc='left')
ax2.set_ylabel('modes covered (of 8)'); ax2.set_ylim(0, 8.4); ax2.set_title('(b) coverage', loc='left')
h, l = ax2.get_legend_handles_labels()
order = [l.index(s) for s in [STYLE[k][0] for k in ('add:0:1', 'add:0.5:1', 'add:0:0.5', 'add_fixed:0:0.5', 'none:0:1')]]
fig.legend([h[i] for i in order], [l[i] for i in order], loc='lower center', ncol=3,
           frameon=False, fontsize=7.5, handlelength=2.0, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(os.path.join(HERE, 'fig_early.pdf'))
print('wrote fig_early.pdf from', len(files), 'files')
