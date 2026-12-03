#!/usr/bin/env python3
"""Step 1: post-hoc reliability analysis from SAVED out-of-fold predictions.

No training, no checkpoint loading, no access to test data beyond the already
saved held-out probabilities. For each protocol (supplied folds; conservative
group-aware folds) and each representation it computes, on pooled OOF units:

  * discrimination: accuracy, macro-F1, one-vs-rest macro-AUC
  * calibration: top-label ECE (equal-width and equal-mass bins), multiclass
    Brier score, negative log-likelihood, reliability diagrams
  * selective prediction (decision support with deferral): risk-coverage
    curves, AURC, accuracy at fixed coverage, using max-probability, margin,
    entropy and cross-pathway disagreement as deferral signals
  * paired tests between representations: exact McNemar (Holm-adjusted),
    DeLong per class (one-vs-rest, Holm-adjusted), paired bootstrap
    differences for macro-F1, macro-AUC, ECE, Brier and AURC

Usage (from the project root):
    .venv\\Scripts\\python.exe analyze_step1_reliability.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

METHODS = ('global_only', 'lesion_only', 'adaptive_fusion')
LABELS = {'global_only': 'Global-only', 'lesion_only': 'Lesion-only',
          'adaptive_fusion': 'Adaptive fusion'}
PAIRS = (('adaptive_fusion', 'global_only'), ('lesion_only', 'global_only'),
         ('adaptive_fusion', 'lesion_only'))
PCOLS = ['p_meningioma', 'p_glioma', 'p_pituitary']
EPS = 1e-12


# ---------------------------------------------------------------- loading
def load_protocol(resultdir: Path, methods=METHODS):
    """Return {method: DataFrame(pid, fold, true, p_*)} of pooled OOF PID predictions."""
    out = {}
    for m in methods:
        frames = []
        for fold in range(5):
            fdir = resultdir / m / f'fold{fold}'
            pp = pd.read_csv(fdir / 'patient_predictions.csv', dtype={'pid': str})
            sp = pd.read_csv(fdir / 'slice_predictions.csv', dtype={'pid': str})
            # Consistency check: PID probabilities must equal the slice mean.
            chk = sp.groupby('pid')[PCOLS].mean().loc[pp['pid']].to_numpy()
            if not np.allclose(chk, pp[PCOLS].to_numpy(), atol=1e-4):
                raise RuntimeError(f'PID probabilities != slice mean in {fdir}')
            pp['fold'] = fold
            frames.append(pp)
        df = pd.concat(frames, ignore_index=True)
        if df['pid'].duplicated().any():
            raise RuntimeError(f'{m}: a PID appears in more than one test fold')
        out[m] = df.sort_values('pid').reset_index(drop=True)
    ref = out[methods[0]][['pid', 'true']]
    for m in methods[1:]:
        if not ref.equals(out[m][['pid', 'true']]):
            raise RuntimeError('Methods are not evaluated on identical held-out units')
    return out


def to_groups(df: pd.DataFrame, mapping: dict[str, str]):
    """Average PID probabilities within each conservative group (as in the paper)."""
    g = df.assign(unit=df['pid'].map(mapping))
    if g['unit'].isna().any():
        raise RuntimeError('PID missing from group mapping')
    if (g.groupby('unit')['true'].nunique() > 1).any():
        raise RuntimeError('Group with inconsistent labels')
    agg = g.groupby('unit').agg(true=('true', 'first'), fold=('fold', 'first'),
                                **{c: (c, 'mean') for c in PCOLS}).reset_index()
    return agg.rename(columns={'unit': 'pid'})


# ---------------------------------------------------------------- metrics
def probs(df):
    p = df[PCOLS].to_numpy(float)
    return p / p.sum(1, keepdims=True)


def ece(p, y, n_bins=10, mass=False):
    conf = p.max(1)
    corr = (p.argmax(1) == y).astype(float)
    if mass:
        order = np.argsort(conf)
        bins = np.array_split(order, n_bins)
    else:
        edges = np.linspace(0, 1, n_bins + 1)
        idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
        bins = [np.flatnonzero(idx == b) for b in range(n_bins)]
    return sum(len(b) / len(y) * abs(corr[b].mean() - conf[b].mean()) for b in bins if len(b))


def brier(p, y):
    onehot = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - onehot) ** 2, 1)))


def nll(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1))))


def macro_auc(p, y):
    return float(roc_auc_score(y, p, multi_class='ovr', average='macro'))


SIGNALS = {
    'max_prob': lambda p: p.max(1),
    'margin': lambda p: np.sort(p, 1)[:, -1] - np.sort(p, 1)[:, -2],
    'neg_entropy': lambda p: np.sum(p * np.log(np.clip(p, EPS, 1)), 1),
}


def risk_coverage(conf, correct):
    """Sort by decreasing confidence; risk = error rate among accepted units."""
    order = np.argsort(-conf, kind='stable')
    err = 1 - correct[order]
    n = len(err)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return cov, risk


def aurc(conf, correct):
    _, risk = risk_coverage(conf, correct)
    return float(risk.mean())


def acc_at_coverage(conf, correct, c):
    cov, risk = risk_coverage(conf, correct)
    k = int(np.ceil(c * len(conf))) - 1
    return float(1 - risk[k])


def summary_row(p, y):
    pred = p.argmax(1)
    correct = (pred == y).astype(float)
    row = {'n_units': len(y), 'correct': int(correct.sum()),
           'accuracy': float(correct.mean()),
           'macro_f1': float(f1_score(y, pred, average='macro')),
           'macro_auc': macro_auc(p, y),
           'ece_10_width': float(ece(p, y, 10)),
           'ece_10_mass': float(ece(p, y, 10, mass=True)),
           'brier': brier(p, y), 'nll': nll(p, y)}
    for s, fn in SIGNALS.items():
        conf = fn(p)
        row[f'aurc_{s}'] = aurc(conf, correct)
    conf = p.max(1)
    for c in (0.95, 0.90, 0.80):
        row[f'acc_at_cov{int(c*100)}'] = acc_at_coverage(conf, correct, c)
    return row


# ---------------------------------------------------------------- tests
def mcnemar_exact(ca, cb):
    b = int(np.sum((ca == 1) & (cb == 0)))
    c = int(np.sum((ca == 0) & (cb == 1)))
    p = 1.0 if b + c == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5)))
    return b, c, p


def _midrank(x):
    return stats.rankdata(x, method='average')


def delong_paired(y_bin, s1, s2):
    """Paired DeLong test (DeLong et al., 1988) for two correlated AUCs."""
    m = int(y_bin.sum()); n = len(y_bin) - m
    scores = np.vstack([s1, s2])
    order = np.argsort(-y_bin, kind='stable')  # positives first
    sc = scores[:, order]
    tx, ty = sc[:, :m], sc[:, m:]
    aucs, v10, v01 = [], [], []
    for k in range(2):
        tz = _midrank(sc[k]); tx_r = _midrank(tx[k]); ty_r = _midrank(ty[k])
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[:m] - tx_r) / n)
        v01.append(1 - (tz[m:] - ty_r) / m)
    v10, v01 = np.array(v10), np.array(v01)
    s = np.cov(v10) / m + np.cov(v01) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    diff = aucs[0] - aucs[1]
    if var <= 0:
        return aucs[0], aucs[1], diff, 1.0
    z = diff / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(diff), float(2 * stats.norm.sf(abs(z)))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_bootstrap(pa, pb, y, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    fns = {'macro_f1': lambda p, yy: f1_score(yy, p.argmax(1), average='macro'),
           'macro_auc': macro_auc,
           'ece_10_mass': lambda p, yy: ece(p, yy, 10, mass=True),
           'brier': brier,
           'aurc_max_prob': lambda p, yy: aurc(p.max(1), (p.argmax(1) == yy).astype(float))}
    obs = {k: f(pa, y) - f(pb, y) for k, f in fns.items()}
    boots = {k: [] for k in fns}
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        if len(np.unique(y[ix])) < 3:
            continue
        for k, f in fns.items():
            boots[k].append(f(pa[ix], y[ix]) - f(pb[ix], y[ix]))
    res = {}
    for k in fns:
        b = np.asarray(boots[k])
        res[k] = (float(obs[k]), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
    return res


# ---------------------------------------------------------------- figures
def plot_reliability(preds, outpng, title, n_bins=10):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 4.0), sharey=True)
    for ax, (m, (p, y)) in zip(np.atleast_1d(axes), preds.items()):
        conf = p.max(1); corr = (p.argmax(1) == y).astype(float)
        edges = np.linspace(0, 1, n_bins + 1)
        idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
        centers, accs, counts = [], [], []
        for b in range(n_bins):
            sel = idx == b
            if sel.any():
                centers.append(conf[sel].mean()); accs.append(corr[sel].mean()); counts.append(sel.sum())
        ax.plot([0, 1], [0, 1], ls='--', c='0.6', lw=1)
        ax.scatter(centers, accs, s=np.asarray(counts) * 3 + 10, c='#2b6cb0', alpha=.8, zorder=3)
        ax.plot(centers, accs, c='#2b6cb0', lw=1)
        ax.set_title(f'{LABELS[m]}\nECE={ece(p, y, n_bins):.3f}', fontsize=10)
        ax.set_xlabel('Mean confidence'); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
        ax.grid(alpha=.25)
    np.atleast_1d(axes)[0].set_ylabel('Observed accuracy')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(); fig.savefig(outpng, dpi=300); plt.close(fig)


def plot_risk_coverage(preds, outpng, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    colors = {'global_only': '#2b6cb0', 'lesion_only': '#c05621', 'adaptive_fusion': '#2f855a'}
    for m, (p, y) in preds.items():
        corr = (p.argmax(1) == y).astype(float)
        cov, risk = risk_coverage(p.max(1), corr)
        ax.plot(cov, risk * 100, label=f'{LABELS[m]} (AURC={aurc(p.max(1), corr)*100:.2f}%)',
                c=colors.get(m), lw=1.6)
    ax.set_xlabel('Coverage (fraction of units decided automatically)')
    ax.set_ylabel('Selective risk (% errors among accepted)')
    ax.set_xlim(0.3, 1.0); ax.grid(alpha=.25); ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(outpng, dpi=300); plt.close(fig)


# ---------------------------------------------------------------- main
def analyse_level(name, preds, outdir, n_boot, seed):
    y = next(iter(preds.values()))[1]
    rows = [{'level': name, 'method': m, **summary_row(p, y)} for m, (p, _) in preds.items()]
    # Cross-pathway disagreement as an additional deferral signal for fusion.
    if set(METHODS) <= set(preds):
        pg, pl, pf = (preds[m][0] for m in METHODS)
        agree = ((pg.argmax(1) == pl.argmax(1)) & (pl.argmax(1) == pf.argmax(1))).astype(float)
        conf = agree + pf.max(1) * 0.5  # agreeing units first, then by fusion confidence
        corr = (pf.argmax(1) == y).astype(float)
        dis = {'level': name, 'method': 'adaptive_fusion+disagreement_deferral',
               'n_units': len(y), 'units_all_agree': int(agree.sum()),
               'accuracy_when_all_agree': float(corr[agree == 1].mean()),
               'errors_when_all_agree': int((1 - corr[agree == 1]).sum()),
               'errors_when_disagree': int((1 - corr[agree == 0]).sum()),
               'aurc_disagreement': aurc(conf, corr)}
    else:
        dis = None

    tests = []
    mc_p, dl_rows = [], []
    for a, b in PAIRS:
        if a not in preds or b not in preds:
            continue
        pa, pb = preds[a][0], preds[b][0]
        ca = (pa.argmax(1) == y).astype(int); cb = (pb.argmax(1) == y).astype(int)
        only_a, only_b, p = mcnemar_exact(ca, cb)
        bs = paired_bootstrap(pa, pb, y, n_boot, seed)
        row = {'level': name, 'comparison': f'{a} - {b}', 'only_first_correct': only_a,
               'only_second_correct': only_b, 'mcnemar_p': p}
        for k, (d, lo, hi) in bs.items():
            row[f'{k}_diff'] = d; row[f'{k}_ci_lo'] = lo; row[f'{k}_ci_hi'] = hi
        tests.append(row); mc_p.append(p)
        for c, cname in enumerate(('meningioma', 'glioma', 'pituitary')):
            yb = (y == c).astype(int)
            a1, a2, d, pd_ = delong_paired(yb, pa[:, c], pb[:, c])
            dl_rows.append({'level': name, 'comparison': f'{a} - {b}', 'class': cname,
                            'auc_first': a1, 'auc_second': a2, 'auc_diff': d, 'delong_p': pd_})
    if tests:
        for row, adj in zip(tests, holm(mc_p)):
            row['mcnemar_p_holm'] = float(adj)
    if dl_rows:
        for row, adj in zip(dl_rows, holm([r['delong_p'] for r in dl_rows])):
            row['delong_p_holm'] = float(adj)

    plot_reliability(preds, outdir / f'reliability_{name}.png', f'Reliability ({name})')
    plot_risk_coverage(preds, outdir / f'risk_coverage_{name}.png', f'Risk-coverage ({name})')
    return rows, dis, tests, dl_rows


def run_protocol(tag, resultdir, outdir, mapping, n_boot, seed):
    outdir.mkdir(parents=True, exist_ok=True)
    data = load_protocol(resultdir)
    levels = {'pid': {m: (probs(df), df['true'].to_numpy(int)) for m, df in data.items()}}
    if mapping is not None:
        g = {m: to_groups(df, mapping) for m, df in data.items()}
        levels['group'] = {m: (probs(df), df['true'].to_numpy(int)) for m, df in g.items()}
    allm, alld, allt, alldl = [], [], [], []
    for lvl, preds in levels.items():
        m, d, t, dl = analyse_level(lvl, preds, outdir, n_boot, seed)
        allm += m; allt += t; alldl += dl
        if d: alld.append(d)
    pd.DataFrame(allm).to_csv(outdir / 'reliability_metrics.csv', index=False)
    pd.DataFrame(allt).to_csv(outdir / 'paired_tests.csv', index=False)
    pd.DataFrame(alldl).to_csv(outdir / 'delong_per_class.csv', index=False)
    pd.DataFrame(alld).to_csv(outdir / 'disagreement_deferral.csv', index=False)
    print(f'\n===== {tag} =====')
    cols = ['level', 'method', 'correct', 'n_units', 'macro_f1', 'macro_auc', 'ece_10_mass',
            'brier', 'nll', 'aurc_max_prob', 'acc_at_cov90', 'acc_at_cov80']
    print(pd.DataFrame(allm)[cols].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(pd.DataFrame(allt)[['level', 'comparison', 'only_first_correct', 'only_second_correct',
                              'mcnemar_p', 'mcnemar_p_holm', 'macro_f1_diff', 'macro_f1_ci_lo',
                              'macro_f1_ci_hi', 'ece_10_mass_diff', 'ece_10_mass_ci_lo',
                              'ece_10_mass_ci_hi']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(pd.DataFrame(alldl).to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    if alld:
        print(pd.DataFrame(alld).to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    return {'metrics': allm, 'tests': allt, 'delong': alldl, 'disagreement': alld}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--official', default='results_paper1_STRICT_FINAL_seed42/real_official')
    ap.add_argument('--groupaware', default='results_paper1_GROUPAWARE_seed42/real_stem')
    ap.add_argument('--pid-mapping', default='results_paper1_GROUPAWARE_seed42/GROUPAWARE_PID_MAPPING.csv')
    ap.add_argument('--output', default='results_step1_reliability')
    ap.add_argument('--bootstrap', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=20261201)
    a = ap.parse_args()
    out = Path(a.output)
    mp = pd.read_csv(a.pid_mapping, dtype=str)
    mapping = dict(zip(mp['raw_pid'], mp['conservative_group_id']))
    res = {
        'official_folds': run_protocol('Supplied folds', Path(a.official), out / 'official', None,
                                       a.bootstrap, a.seed),
        'groupaware_folds': run_protocol('Conservative group-aware folds', Path(a.groupaware),
                                         out / 'groupaware', mapping, a.bootstrap, a.seed),
        'notes': ['Post-hoc analysis of saved OOF probabilities; no retraining or re-selection.',
                  'Bootstrap resamples evaluation units (PIDs or conservative groups).',
                  'Holm adjustment within each family (3 McNemar; 9 DeLong per level).',
                  'ECE on ~200 units is noisy; equal-mass binning reported as primary.'],
        'bootstrap': a.bootstrap, 'seed': a.seed,
    }
    (out / 'STEP1_SUMMARY.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('\nSaved to', out.resolve())


if __name__ == '__main__':
    main()
