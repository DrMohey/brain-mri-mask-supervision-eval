#!/usr/bin/env python3
"""How much does a naive random slice-level split inflate reported performance?

Compares, for the same model, training seed and hyper-parameters:
  * naive stratified random slice split (patients shared across train/test), and
  * conservative group-aware split (no patient/group overlap),
at the SLICE level, i.e. the unit most papers on this dataset report.
Also reports the leakage itself: share of test slices whose PID occurs in training.

    .venv\\Scripts\\python.exe analyze_split_inflation.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PCOLS = ['p_meningioma', 'p_glioma', 'p_pituitary']
# arm -> (random-split dir, group-aware dir, method)
DEFAULT = {
    'segfree_seed42': ('results_randsplit_segfree_seed42', 'results_rev_segfree_seed42', 'global_only'),
    'global_seed42': ('results_randsplit_seed42', 'results_paper1_GROUPAWARE_seed42', 'global_only'),
    'fusion_seed42': ('results_randsplit_seed42', 'results_paper1_GROUPAWARE_seed42', 'adaptive_fusion'),
}


def slice_preds(d, method):
    frames = []
    for f in range(5):
        fd = Path(d) / 'real_stem' / method / f'fold{f}'
        if not (fd / 'metrics.json').exists():
            return None
        sp = pd.read_csv(fd / 'slice_predictions.csv', dtype={'pid': str})
        tr = np.load(fd / 'split_indices.npz')['train']
        sp['fold'] = f
        sp['_train_rows'] = [tr] * len(sp)
        frames.append(sp)
    return pd.concat(frames, ignore_index=True)


def summarise(sp, pids_all):
    y = sp['true'].to_numpy(int); pred = sp[PCOLS].to_numpy().argmax(1)
    per_fold = [accuracy_score(g['true'], g[PCOLS].to_numpy().argmax(1)) for _, g in sp.groupby('fold')]
    leak = []
    for _, g in sp.groupby('fold'):
        train_pids = set(pids_all[g['_train_rows'].iloc[0]])
        leak.append(np.isin(g['pid'].to_numpy(), list(train_pids)).mean())
    return {'slices': len(y), 'slice_accuracy': accuracy_score(y, pred),
            'slice_macro_f1': f1_score(y, pred, average='macro'),
            'fold_acc_mean': float(np.mean(per_fold)), 'fold_acc_sd': float(np.std(per_fold, ddof=1)),
            'test_slices_with_pid_in_train': float(np.mean(leak))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default='data/cheng_224.npz')
    ap.add_argument('--bootstrap', type=int, default=5000)
    ap.add_argument('--output', default='results_split_inflation')
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    with np.load(a.cache, allow_pickle=False) as z:
        pids_all = np.asarray(z['pids']).astype(str)
    rows = []
    rng = np.random.default_rng(20261203)
    for arm, (rand_dir, grp_dir, method) in DEFAULT.items():
        r, g = slice_preds(rand_dir, method), slice_preds(grp_dir, method)
        if r is None or g is None:
            print(f'{arm}: not available yet'); continue
        sr, sg = summarise(r, pids_all), summarise(g, pids_all)
        # Unpaired bootstrap of the accuracy gap, resampling PATIENTS (all their test slices)
        # so that correlated slices are not treated as independent.
        def boot_acc(df):
            pids = df['pid'].unique()
            grp = {p: ix for p, ix in df.groupby('pid').indices.items()}
            c = (df[PCOLS].to_numpy().argmax(1) == df['true'].to_numpy()).astype(float)
            res = np.empty(a.bootstrap)
            for i in range(a.bootstrap):
                take = np.concatenate([grp[p] for p in rng.choice(pids, len(pids))])
                res[i] = c[take].mean()
            return res
        gap = boot_acc(r) - boot_acc(g)
        rows.append({'arm': arm,
                     **{f'random_{k}': v for k, v in sr.items()},
                     **{f'group_{k}': v for k, v in sg.items()},
                     'acc_inflation_pp': 100 * (sr['slice_accuracy'] - sg['slice_accuracy']),
                     'acc_inflation_ci_lo': 100 * np.percentile(gap, 2.5),
                     'acc_inflation_ci_hi': 100 * np.percentile(gap, 97.5),
                     'error_rate_ratio_group_over_random':
                         (1 - sg['slice_accuracy']) / max(1 - sr['slice_accuracy'], 1e-9)})
    if rows:
        df = pd.DataFrame(rows); df.to_csv(out / 'split_inflation.csv', index=False)
        cols = ['arm', 'random_slice_accuracy', 'group_slice_accuracy', 'acc_inflation_pp', 'acc_inflation_ci_lo',
                'acc_inflation_ci_hi', 'error_rate_ratio_group_over_random', 'random_test_slices_with_pid_in_train',
                'group_test_slices_with_pid_in_train']
        print(df[cols].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
        print('Saved to', out.resolve())


if __name__ == '__main__':
    main()
