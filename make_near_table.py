"""Cells for the near-mode tables of the paper, read from ext/near/*.json.

    python make_near_table.py

GMM: near-mode coverage (nearcov.py, distances in the span of the means).
Many-Well: basin-core coverage (mw_core.py, ext/near/core_mw.json).
Every row needs exactly two seeds; pairs are printed as "a,b" when the seeds differ.
"""
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
NEAR = os.path.join(HERE, 'ext', 'near')
CORE = json.load(open(os.path.join(NEAR, 'core_mw.json')))
REF = ('exact target', 'reference process')


def runs(prefix):
    fs = sorted(glob.glob(os.path.join(NEAR, f'{prefix}_s*.json')))
    assert len(fs) == 2, (prefix, fs)
    out = {}
    for f in fs:
        core = CORE.get(os.path.basename(f), {})
        for r in json.load(open(f))['runs']:
            r = dict(r)
            if r['arm'] in core:
                r.update(core[r['arm']])
            lst = out.setdefault(r['arm'], [])
            if r['arm'] in REF and len(lst) == 2:
                continue
            lst.append(r)
    return out


def ints(v):
    return f'{v[0]}' if len(set(v)) == 1 else ','.join(str(x) for x in v)


def flt(v, d=2):
    v = [x for x in v if x == x]
    if not v:
        return 'NaN'
    lo, hi = min(v), max(v)
    a, b = f'{lo:.{d}f}', f'{hi:.{d}f}'
    return a if a == b else f'{a}--{b}'


def row(rs, keys):
    assert len(rs) == 2, (rs[0]['arm'], len(rs))
    cells = []
    for k in keys:
        v = [r.get(k, float('nan')) for r in rs]
        cells.append(ints(v) if k in ('modes_covered', 'ta0.25', 'near_cov', 'core_cov') else flt(v))
    return cells


def show(title, prefix, arms, keys):
    R = runs(prefix)
    print(f'\n## {title}   [{" | ".join(keys)}]')
    for a in arms:
        assert a in R, (prefix, a)
        print(f'  {a:20s}', ' | '.join(row(R[a], keys)))


G = ['modes_covered', 'near_cov', 'near_mass', 'mode_w_l1', 'ed']
M = ['modes_covered', 'ta0.25', 'core_cov', 'core_mass', 'mode_w_l1', 'ed']
show('GMM d=16 PIS', 'gmm16', list(REF) + ['a-additive', 'c-feature', 'b-noscore', 'd-noscore-big',
     'e-covinit', 'learned[.5,1)', 'learned[0,.5)', 'learned[.9,1)', 'fixed[0,1)', 'fixed[0,.5)',
     'fixed[.9,1)'], G)
show('GMM d=64 PIS', 'gmm64', list(REF) + ['a-additive', 'c-feature', 'b-noscore', 'learned[.5,1)',
     'fixed[0,1)', 'fixed[0,.5)'], G)
for p, arms in [('x_adj_gmm', ['b-noscore', 'a-additive', 'c-feature', 'win[0,.5)', 'win[.5,1)', 'win[.9,1)']),
                ('x_adjfix', ['add_fixed:0:1', 'add_fixed:0:0.5', 'add_fixed:0.9:1']),
                ('x_fs_gmm', ['b-noscore', 'a-additive', 'c-feature', 'win[0,.5)', 'win[.5,1)', 'win[.9,1)',
                              'fixed[0,1)', 'fixed[0,.5)', 'fixed[.9,1)']),
                ('x_bms0_gmm', ['b-noscore', 'a-additive', 'c-feature', 'win[0,.5)', 'win[.5,1)', 'win[.9,1)',
                                'fixed[0,1)', 'fixed[0,.5)', 'fixed[.9,1)']),
                ('x_bms10_gmm', ['b-noscore', 'a-additive', 'c-feature', 'win[0,.5)', 'win[.5,1)', 'win[.9,1)',
                                 'fixed[0,1)', 'fixed[0,.5)', 'fixed[.9,1)']),
                ('x_fs_d64', ['b-noscore', 'a-additive', 'c-feature', 'fixed[0,1)']),
                ('x_bms10_d64', ['b-noscore', 'a-additive', 'c-feature', 'fixed[0,1)'])]:
    show(p, p, arms, G)

show('MW d=16 PIS T=50 isolation', 'mw16', list(REF) + ['a-additive', 'b-noscore', 'c-feature',
     'd-noscore-big', 'e-covinit', 'learned[.5,1)', 'learned[.9,1)', 'learned[0,.5)', 'fixed[0,.5)',
     'fixed[.9,1)'], M)
show('MW d=16 PIS T=50 windows', 'mw16b', ['learned[.75,1)', 'learned[0,.98)', 'fixed[0,1)',
     'fixed[.75,1)', 'fixed[0,.75)', 'fixed[.5,1)'], M)
show('MW d=16 PIS T=100', 'mw16T100', ['learned[.9,1)', 'fixed[0,1)', 'fixed[.9,1)', 'fixed[0,.5)'], M)
show('MW d=50 PIS T=100', 'mw50T100', list(REF) + ['b-noscore', 'a-additive', 'c-feature',
     'learned[.9,1)', 'fixed[0,1)', 'fixed[0,.5)'], M)
show('MW d=50 AS', 'x_as_mw50', ['none:0:1', 'add:0:1', 'feat:0:1', 'add:0.9:1', 'add_fixed:0:1',
     'add_fixed:0:0.5'], M)
for p in ('x_fs_mw50', 'x_bms0_mw50', 'x_bms10_mw50'):
    show(p, p, ['b-noscore', 'a-additive', 'c-feature', 'win[.9,1)', 'fixed[0,1)', 'fixed[0,.5)'], M)
show('MW d=16 FS', 'x_fs_mw', ['b-noscore', 'a-additive', 'c-feature', 'win[0,.5)', 'win[.5,1)',
     'fixed[0,1)', 'fixed[0,.5)', 'fixed[.9,1)'], M)
show('MW d=16 BMS0', 'x_bms0_mw', ['b-noscore', 'a-additive', 'c-feature', 'win[0,.5)', 'win[.5,1)',
     'fixed[0,.5)'], M)
show('MW d=16 BMS10', 'x_bms10_mw', ['b-noscore', 'a-additive', 'c-feature', 'win[0,.5)', 'win[.5,1)',
     'win[.9,1)', 'fixed[0,1)', 'fixed[0,.5)', 'fixed[.9,1)'], M)
