#!/usr/bin/env python3
"""Robustness analyses requested in the internal review (no new training).

1. Seed-random uncertainty for the planned contrasts: (a) t-interval over the per-seed paired
   macro-F1 differences, (b) hierarchical bootstrap resampling seeds, then groups.
2. Leakage reference at the GROUP level (primary unit) as well as slice level, with a PAIRED
   patient bootstrap (every slice is tested exactly once under both splits).
3. Group-aware slice accuracy of every seed, to set the single-seed random-split gap against seed spread.

    .venv\\Scripts\\python.exe analyze_robustness.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import analyze_step1_reliability as A
from analyze_multiseed import macro_f1_fast

PC = ['p_meningioma', 'p_glioma', 'p_pituitary']
OUT = Path('results_robustness'); OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261203)
mp = pd.read_csv('results_paper1_GROUPAWARE_seed42/GROUPAWARE_PID_MAPPING.csv', dtype=str)
MAP = dict(zip(mp.raw_pid, mp.conservative_group_id))
MN = {'global': 'global_only', 'lesion': 'lesion_only', 'fusion': 'adaptive_fusion', 'segfree': 'global_only'}


def rdir(bb, arm, s):
    if bb == 'deit':
        if arm == 'segfree':
            return Path(f'results_rev_segfree_seed{s}')
        return Path('results_paper1_GROUPAWARE_seed42' if s == 42 else f'results_rev_seed{s}')
    return Path(f'results_resnet_segfree_seed{s}' if arm == 'segfree' else f'results_resnet_seed{s}')


def slices(d, method):
    fr = []
    for f in range(5):
        p = d / 'real_stem' / method / f'fold{f}' / 'slice_predictions.csv'
        if not p.exists():
            return None
        fr.append(pd.read_csv(p, dtype={'pid': str}))
    return pd.concat(fr, ignore_index=True)


def group_probs(sp):
    g = sp.assign(unit=sp['pid'].map(MAP)).groupby('pid').agg({**{c: 'mean' for c in PC}, 'true': 'first', 'unit': 'first'})
    g = g.groupby('unit').agg({**{c: 'mean' for c in PC}, 'true': 'first'}).sort_index()
    return g[PC].to_numpy(), g['true'].to_numpy(int)


# ---------------- 1. seed-random intervals
rows = []
SEEDS = {'deit': (42, 123, 2026, 7, 314), 'resnet50': (42, 123, 2026)}
for bb, seeds in SEEDS.items():
    P, y = {}, None
    for arm in MN:
        for s in seeds:
            sp = slices(rdir(bb, arm, s), MN[arm])
            if sp is None:
                continue
            p, yy = group_probs(sp)
            y = yy if y is None else y
            P[(arm, s)] = p
    n = len(y)
    for x, b in (('global', 'segfree'), ('fusion', 'global'), ('lesion', 'global')):
        ss = [s for s in seeds if (x, s) in P and (b, s) in P]
        d = np.array([macro_f1_fast(y, P[(x, s)].argmax(1)) - macro_f1_fast(y, P[(b, s)].argmax(1)) for s in ss])
        k = len(d); m = d.mean()
        half = stats.t.ppf(.975, k - 1) * d.std(ddof=1) / np.sqrt(k)
        hb = np.empty(10000)
        for i in range(hb.size):
            sel = rng.choice(ss, k); ix = rng.integers(0, n, n)
            hb[i] = np.mean([macro_f1_fast(y[ix], P[(x, s)][ix].argmax(1)) - macro_f1_fast(y[ix], P[(b, s)][ix].argmax(1))
                             for s in sel])
        lo, hi = np.percentile(hb, [2.5, 97.5])
        rows.append({'backbone': bb, 'contrast': f'{x}-{b}', 'seeds': k, 'mean_pp': 100 * m,
                     'per_seed_pp': ' '.join(f'{100 * v:+.2f}' for v in d),
                     't_lo': 100 * (m - half), 't_hi': 100 * (m + half),
                     'hier_lo': 100 * lo, 'hier_hi': 100 * hi,
                     'n_seeds_positive': int((d > 0).sum())})
R = pd.DataFrame(rows); R.to_csv(OUT / 'seed_random_intervals.csv', index=False)
print('== Seed-random intervals (pp) ==')
print(R.to_string(index=False, float_format=lambda v: f'{v:.2f}'))

# ---------------- 2. leakage reference at group and slice level, paired bootstrap
rows = []
ARMS = {'segfree': ('results_randsplit_segfree_seed42', rdir('deit', 'segfree', 42), 'global_only'),
        'global': ('results_randsplit_seed42', rdir('deit', 'global', 42), 'global_only'),
        'fusion': ('results_randsplit_seed42', rdir('deit', 'fusion', 42), 'adaptive_fusion')}
for arm, (rd, gd, m) in ARMS.items():
    r, g = slices(Path(rd), m), slices(Path(gd), m)
    key = ['pid', 'true'] + ([c for c in ('row', 'index') if c in r.columns][:1])
    # align slices: both splits test every slice once; order by pid then original row/index if available
    if 'row' in r.columns and 'row' in g.columns:
        r = r.sort_values('row').reset_index(drop=True); g = g.sort_values('row').reset_index(drop=True)
        assert (r['row'].to_numpy() == g['row'].to_numpy()).all() and len(r) == 3064
    else:
        raise RuntimeError('slice_predictions.csv has no slice index column; cannot pair')
    cr = (r[PC].to_numpy().argmax(1) == r['true'].to_numpy()).astype(float)
    cg = (g[PC].to_numpy().argmax(1) == g['true'].to_numpy()).astype(float)
    pr, y = group_probs(r); pg, _ = group_probs(g)
    units = r['pid'].map(MAP).to_numpy(); uu = np.unique(units)
    uix = {u: np.flatnonzero(units == u) for u in uu}
    upos = {u: i for i, u in enumerate(sorted(uu))}
    bs, bg = np.empty(5000), np.empty(5000)
    for i in range(5000):
        take = rng.choice(uu, len(uu))
        sl = np.concatenate([uix[u] for u in take]); gi = np.array([upos[u] for u in take])
        bs[i] = cr[sl].mean() - cg[sl].mean()
        bg[i] = macro_f1_fast(y[gi], pr[gi].argmax(1)) - macro_f1_fast(y[gi], pg[gi].argmax(1))
    rows.append({'arm': arm,
                 'slice_acc_random': cr.mean(), 'slice_acc_group': cg.mean(),
                 'slice_gap_pp': 100 * (cr.mean() - cg.mean()),
                 'slice_gap_lo': 100 * np.percentile(bs, 2.5), 'slice_gap_hi': 100 * np.percentile(bs, 97.5),
                 'group_correct_random': int((pr.argmax(1) == y).sum()), 'group_correct_group': int((pg.argmax(1) == y).sum()),
                 'group_f1_random': macro_f1_fast(y, pr.argmax(1)), 'group_f1_group': macro_f1_fast(y, pg.argmax(1)),
                 'group_gap_pp': 100 * (macro_f1_fast(y, pr.argmax(1)) - macro_f1_fast(y, pg.argmax(1))),
                 'group_gap_lo': 100 * np.percentile(bg, 2.5), 'group_gap_hi': 100 * np.percentile(bg, 97.5)})
L = pd.DataFrame(rows); L.to_csv(OUT / 'leakage_paired.csv', index=False)
print('\n== Leakage reference, paired (seed 42) ==')
print(L.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

# ---------------- 3. group-aware slice accuracy across seeds (DeiT)
rows = []
for arm in ('segfree', 'global', 'fusion'):
    for s in SEEDS['deit']:
        sp = slices(rdir('deit', arm, s), MN[arm])
        rows.append({'arm': arm, 'seed': s, 'slice_acc': (sp[PC].to_numpy().argmax(1) == sp['true'].to_numpy()).mean()})
G = pd.DataFrame(rows); G.to_csv(OUT / 'groupaware_slice_acc_by_seed.csv', index=False)
print('\n== Group-aware slice accuracy by seed (DeiT) ==')
print(G.pivot(index='arm', columns='seed', values='slice_acc').to_string(float_format=lambda v: f'{100 * v:.2f}'))
