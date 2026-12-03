#!/usr/bin/env python3
"""Exploratory (not in the plan): does the split change the supervision contrast itself?

Interaction = [acc(global) - acc(segfree)] under the random slice split minus the same difference under the
group-aware split, slice level, DeiT-Tiny, seeds 42/123/2026; group bootstrap with seeds fixed (5,000 resamples).

    .venv\\Scripts\\python.exe analyze_interaction.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_controls import slices, run_dir, METHOD, MAP, PC

SEEDS = (42, 123, 2026)
rng = np.random.default_rng(20261205)


def corr(sp):
    return (sp[PC].to_numpy().argmax(1) == sp['true'].to_numpy()).astype(float)


C, units = {}, None
for s in SEEDS:
    for arm in ('segfree', 'global'):
        for split in ('random', 'group'):
            sp = slices(run_dir(arm, s, split), METHOD[arm])
            C[(arm, split, s)] = corr(sp)
            units = sp['pid'].map(MAP).to_numpy()
rows = []
for s in SEEDS:
    dr = C[('global', 'random', s)].mean() - C[('segfree', 'random', s)].mean()
    dg = C[('global', 'group', s)].mean() - C[('segfree', 'group', s)].mean()
    rows.append({'seed': s, 'sup_random_pp': 100 * dr, 'sup_group_pp': 100 * dg, 'interaction_pp': 100 * (dr - dg)})
D = pd.DataFrame(rows)
uu = np.unique(units); uix = {u: np.flatnonzero(units == u) for u in uu}
B = np.empty((5000, 3))
for i in range(5000):
    sl = np.concatenate([uix[u] for u in rng.choice(uu, len(uu))])
    v = []
    for s in SEEDS:
        dr = C[('global', 'random', s)][sl].mean() - C[('segfree', 'random', s)][sl].mean()
        dg = C[('global', 'group', s)][sl].mean() - C[('segfree', 'group', s)][sl].mean()
        v.append([dr, dg, dr - dg])
    B[i] = 100 * np.mean(v, 0)
lo, hi = np.percentile(B, [2.5, 97.5], 0)
S = pd.DataFrame({'quantity': ['supervision, random split', 'supervision, group-aware split', 'interaction'],
                  'mean_pp': D[['sup_random_pp', 'sup_group_pp', 'interaction_pp']].mean().to_numpy(),
                  'ci_lo': lo, 'ci_hi': hi})
Path('results_controls').mkdir(exist_ok=True)
D.to_csv('results_controls/interaction_per_seed.csv', index=False); S.to_csv('results_controls/interaction_summary.csv', index=False)
print(D.round(3).to_string(index=False)); print(S.round(3).to_string(index=False))
