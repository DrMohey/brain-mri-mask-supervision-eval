#!/usr/bin/env python3
"""Addendum-3 analyses (PREDECLARED_ANALYSIS_PLAN.md): shuffled-mask control and multi-seed leakage reference.

    .venv\\Scripts\\python.exe analyze_controls.py
Missing runs are skipped and reported, so the script can be run while training is still going.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import analyze_step1_reliability as A
from analyze_multiseed import macro_f1_fast

PC = ['p_meningioma', 'p_glioma', 'p_pituitary']
OUT = Path('results_controls'); OUT.mkdir(exist_ok=True)
NB = 10000
mp = pd.read_csv('results_paper1_GROUPAWARE_seed42/GROUPAWARE_PID_MAPPING.csv', dtype=str)
MAP = dict(zip(mp.raw_pid, mp.conservative_group_id))
SEEDS = (42, 123, 2026)


def run_dir(arm, s, split='group'):
    if split == 'random':
        return Path(f'results_randsplit_segfree_seed{s}' if arm == 'segfree' else f'results_randsplit_seed{s}')
    return Path({'segfree': f'results_rev_segfree_seed{s}', 'shuffled': f'results_shufmask_seed{s}',
                 'global': 'results_paper1_GROUPAWARE_seed42' if s == 42 else f'results_rev_seed{s}',
                 'fusion': 'results_paper1_GROUPAWARE_seed42' if s == 42 else f'results_rev_seed{s}'}[arm])


METHOD = {'segfree': 'global_only', 'shuffled': 'global_only', 'global': 'global_only', 'fusion': 'adaptive_fusion'}


def slices(d, method):
    fr = []
    for f in range(5):
        p = d / 'real_stem' / method / f'fold{f}'
        if not (p / 'metrics.json').exists():
            return None
        fr.append(pd.read_csv(p / 'slice_predictions.csv', dtype={'pid': str}))
    return pd.concat(fr, ignore_index=True).sort_values('row').reset_index(drop=True)


def group_probs(sp):
    g = sp.assign(unit=sp['pid'].map(MAP)).groupby('pid').agg({**{c: 'mean' for c in PC}, 'true': 'first', 'unit': 'first'})
    g = g.groupby('unit').agg({**{c: 'mean' for c in PC}, 'true': 'first'}).sort_index()
    return g[PC].to_numpy(), g['true'].to_numpy(int)


def pct(a):
    return np.percentile(a, [2.5, 97.5])


rng = np.random.default_rng(20261204)

# ======================= B. shuffled-mask control =======================
P, y = {}, None
for arm in ('global', 'shuffled', 'segfree'):
    for s in SEEDS:
        sp = slices(run_dir(arm, s), METHOD[arm])
        if sp is None:
            print(f'[B] missing: {arm} seed {s}'); continue
        p, yy = group_probs(sp); y = yy if y is None else y; P[(arm, s)] = p
rows = []
if y is not None:
    n = len(y)
    f1 = lambda arm, s, ix=slice(None): macro_f1_fast(y[ix], P[(arm, s)][ix].argmax(1))
    for name, x, b in (('B1 global - shuffled', 'global', 'shuffled'), ('B2 shuffled - segfree', 'shuffled', 'segfree'),
                       ('ref global - segfree', 'global', 'segfree')):
        ss = [s for s in SEEDS if (x, s) in P and (b, s) in P]
        if not ss:
            continue
        d = np.array([f1(x, s) - f1(b, s) for s in ss])
        fixed, hier = np.empty(NB), np.empty(NB)
        for i in range(NB):
            ix = rng.integers(0, n, n)
            fixed[i] = np.mean([f1(x, s, ix) - f1(b, s, ix) for s in ss])
            sel = rng.choice(ss, len(ss))
            hier[i] = np.mean([f1(x, s, ix) - f1(b, s, ix) for s in sel])
        ex = np.mean([P[(x, s)] for s in ss], 0); eb = np.mean([P[(b, s)] for s in ss], 0)
        o1, o2, pm = A.mcnemar_exact((ex.argmax(1) == y).astype(int), (eb.argmax(1) == y).astype(int))
        lo, hi = pct(fixed); hlo, hhi = pct(hier)
        rows.append({'contrast': name, 'seeds': ','.join(map(str, ss)), 'mean_pp': 100 * d.mean(),
                     'per_seed_pp': ' '.join(f'{100 * v:+.2f}' for v in d),
                     'ci_fixed_lo': 100 * lo, 'ci_fixed_hi': 100 * hi, 'ci_random_lo': 100 * hlo, 'ci_random_hi': 100 * hhi,
                     'equivalent_2pp_fixed': bool(lo > -.02 and hi < .02),
                     'ensemble_only_first': o1, 'ensemble_only_second': o2, 'ensemble_mcnemar_p': pm})
    per = [{'arm': arm, 'seed': s, 'correct': int((P[(arm, s)].argmax(1) == y).sum()), 'macro_f1': f1(arm, s)}
           for (arm, s) in P]
    pd.DataFrame(per).to_csv(OUT / 'shuffled_per_seed.csv', index=False)
    print('== B. per seed (correct/209) ==')
    print(pd.DataFrame(per).pivot(index='arm', columns='seed', values='correct').to_string())
B = pd.DataFrame(rows); B.to_csv(OUT / 'shuffled_contrasts.csv', index=False)
if len(B):
    print('\n== B. contrasts (pp) ==')
    print(B.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

# ======================= A. multi-seed leakage reference =======================
rows, cache = [], {}
for arm in ('segfree', 'global', 'fusion'):
    for s in SEEDS:
        r, g = slices(run_dir(arm, s, 'random'), METHOD[arm]), slices(run_dir(arm, s), METHOD[arm])
        if r is None or g is None:
            print(f'[A] missing: {arm} seed {s}'); continue
        assert len(r) == len(g) == 3064 and (r['row'].to_numpy() == g['row'].to_numpy()).all()
        cr = (r[PC].to_numpy().argmax(1) == r['true'].to_numpy()).astype(float)
        cg = (g[PC].to_numpy().argmax(1) == g['true'].to_numpy()).astype(float)
        pr, yy = group_probs(r); pg, _ = group_probs(g)
        cache[(arm, s)] = (cr, cg, pr, pg, yy, r['pid'].map(MAP).to_numpy())
        rows.append({'arm': arm, 'seed': s, 'slice_acc_random': cr.mean(), 'slice_acc_group': cg.mean(),
                     'slice_gap_pp': 100 * (cr.mean() - cg.mean()),
                     'group_correct_random': int((pr.argmax(1) == yy).sum()), 'group_correct_group': int((pg.argmax(1) == yy).sum()),
                     'group_f1_gap_pp': 100 * (macro_f1_fast(yy, pr.argmax(1)) - macro_f1_fast(yy, pg.argmax(1)))})
Aper = pd.DataFrame(rows); Aper.to_csv(OUT / 'leakage_per_seed.csv', index=False)
summ = []
for arm in ('segfree', 'global', 'fusion'):
    ss = [s for s in SEEDS if (arm, s) in cache]
    if not ss:
        continue
    units = cache[(arm, ss[0])][5]; uu = np.unique(units)
    uix = {u: np.flatnonzero(units == u) for u in uu}; upos = {u: i for i, u in enumerate(sorted(uu))}
    sf, sh, gf = np.empty(5000), np.empty(5000), np.empty(5000)
    for i in range(5000):
        take = rng.choice(uu, len(uu)); sl = np.concatenate([uix[u] for u in take]); gi = np.array([upos[u] for u in take])
        gaps = {s: cache[(arm, s)][0][sl].mean() - cache[(arm, s)][1][sl].mean() for s in ss}
        sf[i] = np.mean(list(gaps.values())); sh[i] = np.mean([gaps[s] for s in rng.choice(ss, len(ss))])
        gf[i] = np.mean([macro_f1_fast(cache[(arm, s)][4][gi], cache[(arm, s)][2][gi].argmax(1)) -
                         macro_f1_fast(cache[(arm, s)][4][gi], cache[(arm, s)][3][gi].argmax(1)) for s in ss])
    a = Aper[Aper.arm == arm]
    summ.append({'arm': arm, 'seeds': ','.join(map(str, ss)), 'slice_gap_mean_pp': a.slice_gap_pp.mean(),
                 'slice_gap_ci_fixed': f'[{100 * pct(sf)[0]:.2f}, {100 * pct(sf)[1]:.2f}]',
                 'slice_gap_ci_random': f'[{100 * pct(sh)[0]:.2f}, {100 * pct(sh)[1]:.2f}]',
                 'group_f1_gap_mean_pp': a.group_f1_gap_pp.mean(),
                 'group_f1_gap_ci_fixed': f'[{100 * pct(gf)[0]:.2f}, {100 * pct(gf)[1]:.2f}]',
                 'min_random_slice_acc': a.slice_acc_random.min(), 'max_group_slice_acc': a.slice_acc_group.max()})
S = pd.DataFrame(summ); S.to_csv(OUT / 'leakage_summary.csv', index=False)
if len(Aper):
    print('\n== A. leakage per seed ==')
    print(Aper.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\n== A. leakage summary ==')
    print(S.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
print('\nSaved to', OUT.resolve())
