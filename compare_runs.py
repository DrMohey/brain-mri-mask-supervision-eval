#!/usr/bin/env python3
"""Paired comparison of arbitrary trained runs evaluated on the SAME group-aware folds.

Each --run is LABEL=RESULT_DIR:METHOD, where RESULT_DIR contains METHOD/fold0..4.
The first run is the reference for paired tests. Reuses the metric/test code of
analyze_step1_reliability.py.

Example:
  .venv\\Scripts\\python.exe compare_runs.py --output results_rev_compare_segfree_seed42 ^
     --run segfree_global=results_rev_segfree_seed42/real_stem:global_only ^
     --run segsup_global=results_paper1_GROUPAWARE_seed42/real_stem:global_only ^
     --run segsup_lesion=results_paper1_GROUPAWARE_seed42/real_stem:lesion_only ^
     --run segsup_fusion=results_paper1_GROUPAWARE_seed42/real_stem:adaptive_fusion
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_step1_reliability as A


def load_run(spec):
    label, rest = spec.split('=', 1)
    d, method = rest.rsplit(':', 1)
    df = A.load_protocol(Path(d), methods=(method,))[method]
    return label, df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True)
    ap.add_argument('--pid-mapping', default='results_paper1_GROUPAWARE_seed42/GROUPAWARE_PID_MAPPING.csv')
    ap.add_argument('--output', required=True)
    ap.add_argument('--bootstrap', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=20261201)
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    runs = dict(load_run(s) for s in a.run)
    labels = list(runs)
    ref = runs[labels[0]][['pid', 'true']]
    for k in labels[1:]:
        if not ref.equals(runs[k][['pid', 'true']]):
            raise RuntimeError(f'{k}: different held-out units than {labels[0]}')
    mp = pd.read_csv(a.pid_mapping, dtype=str)
    mapping = dict(zip(mp['raw_pid'], mp['conservative_group_id']))
    levels = {'pid': {k: (A.probs(df), df['true'].to_numpy(int)) for k, df in runs.items()},
              'group': {k: (A.probs(g), g['true'].to_numpy(int))
                        for k, g in ((k, A.to_groups(df, mapping)) for k, df in runs.items())}}
    mrows, trows = [], []
    for lvl, preds in levels.items():
        y = preds[labels[0]][1]
        for k, (p, _) in preds.items():
            mrows.append({'level': lvl, 'run': k, **A.summary_row(p, y)})
        pv = []
        for k in labels[1:]:
            pa, pb = preds[k][0], preds[labels[0]][0]
            ca = (pa.argmax(1) == y).astype(int); cb = (pb.argmax(1) == y).astype(int)
            b, c, p = A.mcnemar_exact(ca, cb)
            row = {'level': lvl, 'comparison': f'{k} - {labels[0]}', 'only_first_correct': b,
                   'only_second_correct': c, 'mcnemar_p': p}
            for m, (d, lo, hi) in A.paired_bootstrap(pa, pb, y, a.bootstrap, a.seed).items():
                row[f'{m}_diff'] = d; row[f'{m}_ci_lo'] = lo; row[f'{m}_ci_hi'] = hi
            trows.append(row); pv.append(p)
        for row, adj in zip(trows[-len(pv):], A.holm(pv)):
            row['mcnemar_p_holm'] = float(adj)
    # Per-class recall (PID level) to locate where differences arise.
    crow = []
    y = levels['pid'][labels[0]][1]
    for k, (p, _) in levels['pid'].items():
        pred = p.argmax(1)
        crow.append({'run': k, **{f'{n}_correct': f'{int(((pred == y) & (y == c)).sum())}/{int((y == c).sum())}'
                                  for c, n in enumerate(('meningioma', 'glioma', 'pituitary'))}})
    M, T, C = pd.DataFrame(mrows), pd.DataFrame(trows), pd.DataFrame(crow)
    M.to_csv(out / 'metrics.csv', index=False); T.to_csv(out / 'paired_tests.csv', index=False)
    C.to_csv(out / 'class_recall_pid.csv', index=False)
    fmt = lambda v: f'{v:.4f}'
    print(M[['level', 'run', 'correct', 'n_units', 'macro_f1', 'macro_auc', 'ece_10_mass', 'brier', 'nll',
             'aurc_max_prob']].to_string(index=False, float_format=fmt))
    print(T[['level', 'comparison', 'only_first_correct', 'only_second_correct', 'mcnemar_p', 'mcnemar_p_holm',
             'macro_f1_diff', 'macro_f1_ci_lo', 'macro_f1_ci_hi', 'macro_auc_diff', 'macro_auc_ci_lo',
             'macro_auc_ci_hi']].to_string(index=False, float_format=fmt))
    print(C.to_string(index=False))
    print('Saved to', out.resolve())


if __name__ == '__main__':
    main()
