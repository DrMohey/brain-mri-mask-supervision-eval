#!/usr/bin/env python3
"""Multi-seed analysis (predeclared plan: PREDECLARED_ANALYSIS_PLAN.md).

Arms (all on the same conservative group-aware folds, split seed 42):
  segfree  = global token, segmentation-free (seg-weight 0)
  global / lesion / fusion = mask-supervised (seg-weight 0.5)
Training seeds 42, 123, 2026 (all reported, none selected).

Primary endpoint: group-level macro-F1 (209 units). Primary contrast: global - segfree.
Secondary contrasts (same Holm family): fusion - global, lesion - global.

Outputs (results_multiseed/ or --output): per_seed.csv, per_seed_tests.csv,
seed_pooled.csv, deferral.csv, and a printed summary.

    .venv\\Scripts\\python.exe analyze_multiseed.py
    .venv\\Scripts\\python.exe analyze_multiseed.py --backbone resnet50   (after ResNet runs)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_step1_reliability as A

SEEDS = (42, 123, 2026)  # overridden by --seeds
ARMS = ('segfree', 'global', 'lesion', 'fusion')
CONTRASTS = (('global', 'segfree'), ('fusion', 'global'), ('lesion', 'global'))
MNAME = {'global': 'global_only', 'lesion': 'lesion_only', 'fusion': 'adaptive_fusion', 'segfree': 'global_only'}


def run_dirs(backbone):
    if backbone == 'deit':
        sup = {42: 'results_paper1_GROUPAWARE_seed42', 123: 'results_rev_seed123', 2026: 'results_rev_seed2026'}
        sup.update({s: f'results_rev_seed{s}' for s in SEEDS if s not in sup})
        free = {s: f'results_rev_segfree_seed{s}' for s in SEEDS}
    else:
        # RUN_RESNET_EXPERIMENTS.ps1 writes results_resnet_* (not results_resnet50_*)
        sup = {s: f'results_resnet_seed{s}' for s in SEEDS}
        free = {s: f'results_resnet_segfree_seed{s}' for s in SEEDS}
    return sup, free


def macro_f1_fast(y, pred, k=3):
    cm = np.zeros((k, k)); np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0)))


def load(backbone, mapping, level):
    sup, free = run_dirs(backbone)
    P, y, units = {}, None, None
    for s in SEEDS:
        for arm in ARMS:
            d = Path(free[s] if arm == 'segfree' else sup[s]) / 'real_stem'
            if not (d / MNAME[arm] / 'fold4' / 'metrics.json').exists():
                continue
            df = A.load_protocol(d, (MNAME[arm],))[MNAME[arm]]
            if level == 'group':
                df = A.to_groups(df, mapping)
            df = df.sort_values('pid').reset_index(drop=True)
            if y is None:
                y, units = df['true'].to_numpy(int), df['pid'].tolist()
            elif df['pid'].tolist() != units or not np.array_equal(df['true'].to_numpy(int), y):
                raise RuntimeError(f'unit mismatch {arm} seed {s}')
            P[(arm, s)] = A.probs(df)
    return P, y


def main():
    global SEEDS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', default='deit', choices=['deit', 'resnet50'])
    ap.add_argument('--pid-mapping', default='results_paper1_GROUPAWARE_seed42/GROUPAWARE_PID_MAPPING.csv')
    ap.add_argument('--bootstrap', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20261202)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    ap.add_argument('--margin', type=float, default=0.02, help='equivalence margin (macro-F1)')
    ap.add_argument('--output', default=None)
    a = ap.parse_args()
    SEEDS = tuple(a.seeds)
    out = Path(a.output or f'results_multiseed_{a.backbone}'); out.mkdir(parents=True, exist_ok=True)
    mp = pd.read_csv(a.pid_mapping, dtype=str)
    mapping = dict(zip(mp.raw_pid, mp.conservative_group_id))
    rng = np.random.default_rng(a.seed)
    per_seed, tests, pooled, defer = [], [], [], []

    for level in ('group', 'pid'):
        P, y = load(a.backbone, mapping, level)
        n = len(y)
        seeds_ok = [s for s in SEEDS if all((arm, s) in P for arm in ARMS)]
        has = lambda *arms: [s for s in SEEDS if all((x, s) in P for x in arms)]
        # ---- per-seed metrics and paired tests
        for s in has('global'):
            for arm in [x for x in ARMS if (x, s) in P]:
                p = P[(arm, s)]
                per_seed.append({'level': level, 'seed': s, 'arm': arm,
                                 'correct': int((p.argmax(1) == y).sum()), 'n': n,
                                 'macro_f1': macro_f1_fast(y, p.argmax(1)),
                                 'macro_auc': A.macro_auc(p, y)})
            pv = []
            for x, b in [c for c in CONTRASTS if (c[0], s) in P and (c[1], s) in P]:
                ca = (P[(x, s)].argmax(1) == y).astype(int); cb = (P[(b, s)].argmax(1) == y).astype(int)
                o1, o2, p = A.mcnemar_exact(ca, cb)
                tests.append({'level': level, 'seed': s, 'contrast': f'{x}-{b}', 'only_first': o1,
                              'only_second': o2, 'mcnemar_p': p,
                              'f1_diff': macro_f1_fast(y, P[(x, s)].argmax(1)) - macro_f1_fast(y, P[(b, s)].argmax(1))})
                pv.append(p)
            for row, adj in zip(tests[-len(pv):], A.holm(pv)):
                row['mcnemar_p_holm'] = float(adj)

        # ---- seed-pooled: mean over seeds of the paired difference; seed-ensemble (mean probs)
        pv = []
        for x, b in CONTRASTS:
            ss = has(x, b)
            ens = {arm: np.mean([P[(arm, s)] for s in ss], 0) for arm in (x, b)}
            d_obs = np.mean([macro_f1_fast(y, P[(x, s)].argmax(1)) - macro_f1_fast(y, P[(b, s)].argmax(1))
                             for s in ss])
            boots = np.empty(a.bootstrap)
            for i in range(a.bootstrap):
                ix = rng.integers(0, n, n)
                boots[i] = np.mean([macro_f1_fast(y[ix], P[(x, s)][ix].argmax(1)) -
                                    macro_f1_fast(y[ix], P[(b, s)][ix].argmax(1)) for s in ss])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ca = (ens[x].argmax(1) == y).astype(int); cb = (ens[b].argmax(1) == y).astype(int)
            o1, o2, p = A.mcnemar_exact(ca, cb)
            pv.append(p)
            pooled.append({'level': level, 'contrast': f'{x}-{b}', 'seeds': ','.join(map(str, ss)),
                           'mean_seed_f1_diff': d_obs, 'ci_lo': lo, 'ci_hi': hi,
                           'p_boot_two_sided': float(2 * min((boots <= 0).mean(), (boots >= 0).mean())),
                           'equivalent_within_margin': bool(lo > -a.margin and hi < a.margin),
                           'ensemble_correct_first': int(ca.sum()), 'ensemble_correct_second': int(cb.sum()),
                           'ensemble_only_first': o1, 'ensemble_only_second': o2, 'ensemble_mcnemar_p': p})
        for row, adj in zip(pooled[-3:], A.holm(pv)):
            row['ensemble_mcnemar_p_holm'] = float(adj)

        # ---- deferral (group level only): compute-matched ensembles at equal coverage
        if level == 'group':
            for s in seeds_ok:
                pg, pl, pf = P[('global', s)], P[('lesion', s)], P[('fusion', s)]
                rep = (pg + pl + pf) / 3
                agree = (pg.argmax(1) == pl.argmax(1)) & (pl.argmax(1) == pf.argmax(1))
                k = int(agree.sum())

                def kept(score, pred):
                    o = np.argsort(-score, kind='stable')[:k]
                    return int((pred[o] != y[o]).sum())
                defer.append({'seed': s, 'kept_units': k, 'coverage': k / n,
                              'errors_total_fusion': int((pf.argmax(1) != y).sum()),
                              'errors_total_rep_ensemble': int((rep.argmax(1) != y).sum()),
                              'kept_err_disagreement': int((rep.argmax(1)[agree] != y[agree]).sum()),
                              'kept_err_fusion_maxprob': kept(pf.max(1), pf.argmax(1)),
                              'kept_err_rep_ensemble_maxprob': kept(rep.max(1), rep.argmax(1))})
            # 3-seed global ensemble (same compute as 3 representations of one seed)
            seedens = np.mean([P[('global', s)] for s in seeds_ok], 0)  # same seeds as the rep. ensembles
            for cov in (1.0, 0.95, 0.90):
                k = int(np.ceil(cov * n))
                row = {'seed': 'compare@cov', 'coverage': cov}
                for name, pr in [('global_3seed_ensemble', seedens)] + \
                        [(f'rep_ensemble_seed{s}', (P[('global', s)] + P[('lesion', s)] + P[('fusion', s)]) / 3)
                         for s in seeds_ok] + [(f'global_single_seed{s}', P[('global', s)]) for s in seeds_ok]:
                    o = np.argsort(-pr.max(1), kind='stable')[:k]
                    row[name] = int((pr.argmax(1)[o] != y[o]).sum())
                defer.append(row)

    PS, T, PO, D = map(pd.DataFrame, (per_seed, tests, pooled, defer))
    PS.to_csv(out / 'per_seed.csv', index=False); T.to_csv(out / 'per_seed_tests.csv', index=False)
    PO.to_csv(out / 'seed_pooled.csv', index=False); D.to_csv(out / 'deferral.csv', index=False)
    f = lambda v: f'{v:.4f}'
    g = PS[PS.level == 'group']
    print('== Per seed, group level (correct/209, macro-F1) ==')
    print(g.pivot(index='arm', columns='seed', values='correct').reindex(list(ARMS)).to_string())
    summ = g.groupby('arm')['macro_f1'].agg(['count', 'mean', 'std', 'min', 'max']).reindex(list(ARMS))
    summ[['mean', 'std', 'min', 'max']] *= 100
    print(summ.to_string(float_format=lambda v: f'{v:.2f}'))
    print('\n== Per-seed paired tests (group) ==')
    print(T[T.level == 'group'].to_string(index=False, float_format=f))
    print('\n== Seed-pooled contrasts ==')
    print(PO.to_string(index=False, float_format=f))
    print('\n== Deferral / compute-matched ensembles (group; errors) ==')
    print(D.to_string(index=False, float_format=f))
    print('\nSaved to', out.resolve())


if __name__ == '__main__':
    main()
