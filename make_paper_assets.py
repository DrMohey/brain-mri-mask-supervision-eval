#!/usr/bin/env python3
"""Generate every number-bearing table and figure of the CMPB manuscript from result files.

Nothing in the manuscript tables is typed by hand: rerun this script after any change.

    .venv\\Scripts\\python.exe make_paper_assets.py --out manuscript_cmpb
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import analyze_step1_reliability as A

ARMS = ('segfree', 'global', 'lesion', 'fusion')
LABEL = {'segfree': 'Seg-free global', 'global': 'Global', 'lesion': 'Lesion', 'fusion': 'Fusion'}
COLOR = {'segfree': '#257de0', 'global': '#f47230', 'lesion': '#00b894', 'fusion': '#f2a600'}
MARK = {'segfree': 'o', 'global': 's', 'lesion': '^', 'fusion': 'D'}
MNAME = {'global': 'global_only', 'lesion': 'lesion_only', 'fusion': 'adaptive_fusion', 'segfree': 'global_only'}
BB = {'deit': dict(seeds=(42, 123, 2026, 7, 314), ms='results_multiseed_deit_5seeds', name='DeiT-Tiny'),
      'resnet50': dict(seeds=(42, 123, 2026), ms='results_multiseed_resnet50', name='ResNet-50')}
INK, INK2 = '#1f1f1f', '#6b6b6b'


def run_dir(bb, arm, s):
    if bb == 'deit':
        if arm == 'segfree':
            return Path(f'results_rev_segfree_seed{s}')
        return Path('results_paper1_GROUPAWARE_seed42' if s == 42 else f'results_rev_seed{s}')
    return Path(f'results_resnet_segfree_seed{s}' if arm == 'segfree' else f'results_resnet_seed{s}')


def fold_metrics(d, method):
    out = []
    for f in range(5):
        p = d / 'real_stem' / method / f'fold{f}' / 'metrics.json'
        if not p.exists():
            return None
        out.append(json.loads(p.read_text(encoding='utf-8')))
    return out


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis='x', color='#e6e6e6', lw=0.6)
    ax.set_axisbelow(True)


def sgn(s):
    return s.replace("-", "$-$")


def pct(v, d=2):
    return f'{100 * v:.{d}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='manuscript_cmpb')
    ap.add_argument('--pid-mapping', default='results_paper1_GROUPAWARE_seed42/GROUPAWARE_PID_MAPPING.csv')
    a = ap.parse_args()
    out = Path(a.out); (out / 'tables').mkdir(parents=True, exist_ok=True); (out / 'figures').mkdir(exist_ok=True)
    mp = pd.read_csv(a.pid_mapping, dtype=str); mapping = dict(zip(mp.raw_pid, mp.conservative_group_id))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.labelcolor': INK})
    numbers = {}

    # ---------- per-arm summary (classification, calibration, selective prediction, Dice)
    rows = []
    for bb, cfg in BB.items():
        ps = pd.read_csv(Path(cfg['ms']) / 'per_seed.csv')
        for arm in ARMS:
            g = ps[(ps.level == 'group') & (ps.arm == arm)]
            pid = ps[(ps.level == 'pid') & (ps.arm == arm)]
            if g.empty:
                continue
            cal = {'ece': [], 'brier': [], 'nll': [], 'aurc': [], 'dice': []}
            for s in g.seed:
                d = run_dir(bb, arm, s)
                df = A.load_protocol(d / 'real_stem', (MNAME[arm],))[MNAME[arm]]
                df = A.to_groups(df, mapping).sort_values('pid')
                p, y = A.probs(df), df['true'].to_numpy(int)
                cal['ece'].append(A.ece(p, y, 10, mass=True)); cal['brier'].append(A.brier(p, y))
                cal['nll'].append(A.nll(p, y)); cal['aurc'].append(A.aurc(p.max(1), (p.argmax(1) == y).astype(float)))
                fm = fold_metrics(d, MNAME[arm])
                # pooled slice Dice: fold means weighted by fold slice counts
                n = np.array([m['segmentation']['n'] for m in fm]); dm = np.array([m['segmentation']['mean_slice_dice'] for m in fm])
                cal['dice'].append(float((n * dm).sum() / n.sum()))
            rows.append({'backbone': bb, 'arm': arm, 'seeds': len(g),
                         'correct_mean': g.correct.mean(), 'correct_min': g.correct.min(), 'correct_max': g.correct.max(),
                         'f1_mean': g.macro_f1.mean(), 'f1_sd': g.macro_f1.std(ddof=1),
                         'pid_f1_mean': pid.macro_f1.mean(), 'auc_mean': g.macro_auc.mean(),
                         **{k: float(np.mean(v)) for k, v in cal.items()}})
    S = pd.DataFrame(rows); S.to_csv(out / 'tables' / 'arm_summary.csv', index=False)

    def arm_table(bb):
        lines = []
        for _, r in S[S.backbone == bb].iterrows():
            dice = '--' if r.arm == 'segfree' else pct(r.dice, 1)
            lines.append(f"{LABEL[r.arm]} & {r.seeds} & {r.correct_mean:.1f} [{r.correct_min:.0f}, {r.correct_max:.0f}] & "
                         f"{pct(r.f1_mean)} $\\pm$ {pct(r.f1_sd)} & {pct(r.pid_f1_mean)} & {pct(r.auc_mean)} & "
                         f"{pct(r.ece, 1)} & {r.brier:.3f} & {r.nll:.3f} & {r.aurc:.4f} & {dice} \\\\")
        return lines
    t = [r'\begin{tabular}{@{}lclccccccccc@{}}\toprule',
         r'Arm & Seeds & Correct/209 & Group macro-F1 (\%) & PID macro-F1 (\%) & AUC (\%) & ECE (\%) & Brier & NLL & AURC & Dice (\%)\\\midrule']
    for bb in BB:
        t.append(rf'\multicolumn{{11}}{{@{{}}l}}{{\emph{{{BB[bb]["name"]}}}}}\\')
        t += arm_table(bb)
    t.append(r'\bottomrule\end{tabular}')
    (out / 'tables' / 'tab_arms.tex').write_text('\n'.join(t) + '\n', encoding='utf-8')

    # ---------- per-seed counts table (supplement-ready, also main text)
    t = [r'\begin{tabular}{@{}llccccc@{}}\toprule', r'Backbone & Arm & \multicolumn{5}{c}{Correct groups out of 209, by training seed}\\',
         r' & & 42 & 123 & 2026 & 7 & 314\\\midrule']
    for bb, cfg in BB.items():
        ps = pd.read_csv(Path(cfg['ms']) / 'per_seed.csv'); g = ps[ps.level == 'group']
        for arm in ARMS:
            vals = [g[(g.arm == arm) & (g.seed == s)].correct for s in (42, 123, 2026, 7, 314)]
            cells = [str(int(v.iloc[0])) if len(v) else '--' for v in vals]
            t.append(f"{BB[bb]['name']} & {LABEL[arm]} & " + ' & '.join(cells) + r' \\')
        t.append(r'\addlinespace')
    t[-1] = r'\bottomrule\end{tabular}'
    (out / 'tables' / 'tab_perseed.tex').write_text('\n'.join(t) + '\n', encoding='utf-8')

    # ---------- contrasts table + forest plot
    C = []
    for bb, cfg in BB.items():
        po = pd.read_csv(Path(cfg['ms']) / 'seed_pooled.csv'); po['backbone'] = bb; C.append(po)
    C = pd.concat(C); C.to_csv(out / 'tables' / 'contrasts.csv', index=False)
    names = {'global-segfree': 'Global $-$ seg-free (supervision)', 'fusion-global': 'Fusion $-$ global',
             'lesion-global': 'Lesion $-$ global'}
    SR = pd.read_csv('results_robustness/seed_random_intervals.csv')
    t = [r'\begin{tabular}{@{}llccccccc@{}}\toprule',
         r'Backbone & Contrast & Seeds & $\Delta$ macro-F1 (pp) & 95\% CI, seeds fixed & 95\% CI, seeds random & $p_\mathrm{boot}$ & Ensemble correct & Ensemble McNemar $p_\mathrm{Holm}$\\\midrule']
    for _, r in C[C.level == 'group'].iterrows():
        h = SR[(SR.backbone == r.backbone) & (SR.contrast == r.contrast)].iloc[0]
        t.append(f"{BB[r.backbone]['name']} & {names[r.contrast]} & {len(str(r.seeds).split(','))} & " +
                 sgn(f"{100 * r.mean_seed_f1_diff:+.2f} & [{100 * r.ci_lo:+.2f}, {100 * r.ci_hi:+.2f}] & "
                     f"[{h.hier_lo:+.2f}, {h.hier_hi:+.2f}]") + f" & {r.p_boot_two_sided:.3f} & "
                 f"{r.ensemble_correct_first} vs {r.ensemble_correct_second} & {r.ensemble_mcnemar_p_holm:.2f} \\\\")
    t.append(r'\bottomrule\end{tabular}')
    (out / 'tables' / 'tab_contrasts.tex').write_text('\n'.join(t) + '\n', encoding='utf-8')

    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    order = ['global-segfree', 'fusion-global', 'lesion-global']
    ypos, ylab = [], []
    y0 = 0
    for c in order:
        for k, bb in enumerate(BB):
            r = C[(C.level == 'group') & (C.contrast == c) & (C.backbone == bb)].iloc[0]
            y = y0 - 0.32 * k
            col = '#257de0' if bb == 'deit' else '#f47230'
            ax.plot([100 * r.ci_lo, 100 * r.ci_hi], [y, y], color=col, lw=2, solid_capstyle='round')
            ax.plot(100 * r.mean_seed_f1_diff, y, MARK['fusion' if bb == 'resnet50' else 'segfree'], color=col, ms=6.5,
                    mec='white', mew=1.2)
            ax.text(100 * r.ci_hi + 0.25, y, f"{100 * r.mean_seed_f1_diff:+.2f}".replace("-", "−"), va='center', fontsize=7.5, color=INK)
            ypos.append(y); ylab.append(f"{names[c].replace('$-$', '−')}  ·  {BB[bb]['name']}")
        y0 -= 1.0
    ax.axvspan(-2, 2, color='#f2f2f2', zorder=0)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(ypos); ax.set_yticklabels(ylab)
    ax.set_xlabel('Difference in group-level macro-F1 (pp), seed-averaged, 95% CI')
    ax.text(-1.95, 0.42, 'equivalence margin ±2 pp', ha='left', fontsize=7, color=INK2)
    style(ax); ax.set_ylim(min(ypos) - 0.4, 0.6)
    fig.tight_layout(); fig.savefig(out / 'figures' / 'fig_contrasts.pdf'); fig.savefig(out / 'figures' / 'fig_contrasts.png', dpi=300)
    plt.close(fig)

    # ---------- per-seed dot plot (two panels)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharex=True)
    for ax, (bb, cfg) in zip(axs, BB.items()):
        ps = pd.read_csv(Path(cfg['ms']) / 'per_seed.csv'); g = ps[ps.level == 'group']
        for i, arm in enumerate(ARMS):
            v = 100 * g[g.arm == arm].macro_f1.to_numpy()
            ax.scatter(v, np.full(len(v), -i), marker=MARK[arm], s=34, color=COLOR[arm], edgecolor='white', lw=1, zorder=3)
            ax.plot([v.mean()] * 2, [-i - 0.28, -i + 0.28], color=INK, lw=1.6)
        ax.set_yticks(-np.arange(len(ARMS))); ax.set_yticklabels([LABEL[x] for x in ARMS])
        ax.set_title(f"{cfg['name']} ({len(cfg['seeds'])} seeds)", fontsize=8.5, color=INK, loc='left')
        style(ax)
    axs[0].set_xlabel('Group-level macro-F1 (%)'); axs[1].set_xlabel('Group-level macro-F1 (%)')
    fig.tight_layout(); fig.savefig(out / 'figures' / 'fig_seeds.pdf'); fig.savefig(out / 'figures' / 'fig_seeds.png', dpi=300)
    plt.close(fig)

    # ---------- split inflation
    I = pd.read_csv('results_split_inflation/split_inflation.csv')
    lab = {'segfree_seed42': 'Seg-free global', 'global_seed42': 'Global', 'fusion_seed42': 'Fusion'}
    LP = pd.read_csv('results_robustness/leakage_paired.csv').set_index('arm')
    SA = pd.read_csv('results_robustness/groupaware_slice_acc_by_seed.csv')
    akey = {'segfree_seed42': 'segfree', 'global_seed42': 'global', 'fusion_seed42': 'fusion'}
    t = [r'\begin{tabular}{@{}lccccccc@{}}\toprule',
         r'Arm (DeiT-Tiny) & \multicolumn{2}{c}{Slice accuracy (\%)} & Gap (pp) & Group-aware range, & \multicolumn{2}{c}{Correct groups /209} & Group macro-F1 gap (pp)\\',
         r' & Random & Group-aware & [95\% CI] & 5 seeds (\%) & Random & Group-aware & [95\% CI]\\\midrule']
    for _, r in I.iterrows():
        q = LP.loc[akey[r.arm]]; sa = 100 * SA[SA.arm == akey[r.arm]].slice_acc
        t.append(f"{lab[r.arm]} & {pct(q.slice_acc_random)} & {pct(q.slice_acc_group)} & "
                 + sgn(f"{q.slice_gap_pp:+.2f} [{q.slice_gap_lo:+.2f}, {q.slice_gap_hi:+.2f}]")
                 + f" & {sa.min():.2f}--{sa.max():.2f} & {int(q.group_correct_random)} & {int(q.group_correct_group)} & "
                 + sgn(f"{q.group_gap_pp:+.2f} [{q.group_gap_lo:+.2f}, {q.group_gap_hi:+.2f}]") + " \\\\")
    t.append(r'\bottomrule\end{tabular}')
    (out / 'tables' / 'tab_inflation.tex').write_text('\n'.join(t) + '\n', encoding='utf-8')
    numbers['leak_random'] = float(I.random_test_slices_with_pid_in_train.iloc[0])

    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    for i, (_, r) in enumerate(I.iterrows()):
        ax.plot([100 * r.group_slice_accuracy, 100 * r.random_slice_accuracy], [-i, -i], color='#cfcfcf', lw=2, zorder=1)
        ax.scatter(100 * r.group_slice_accuracy, -i, marker='o', s=40, color='#257de0', edgecolor='white', zorder=3,
                   label='Group-aware split' if i == 0 else None)
        ax.scatter(100 * r.random_slice_accuracy, -i, marker='s', s=40, color='#f47230', edgecolor='white', zorder=3,
                   label='Random slice split' if i == 0 else None)
        ax.text(100 * r.random_slice_accuracy + 0.3, -i, f"{r.acc_inflation_pp:+.1f} pp", va='center', fontsize=7.5, color=INK)
    ax.set_yticks(-np.arange(len(I))); ax.set_yticklabels([lab[x] for x in I.arm])
    ax.set_xlabel('Pooled slice-level accuracy (%)'); style(ax)
    ax.legend(frameon=False, fontsize=7.5, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_xlim(None, 100 * I.random_slice_accuracy.max() + 2.2)
    fig.tight_layout(); fig.savefig(out / 'figures' / 'fig_inflation.pdf'); fig.savefig(out / 'figures' / 'fig_inflation.png', dpi=300)
    plt.close(fig)

    # ---------- deferral (DeiT) for the supplement
    D = pd.read_csv(Path(BB['deit']['ms']) / 'deferral.csv'); D.to_csv(out / 'tables' / 'deferral_deit.csv', index=False)
    numbers.update({f'{bb}_{r.arm}': dict(r) for bb in BB for _, r in S[S.backbone == bb].iterrows()})
    (out / 'tables' / 'numbers.json').write_text(json.dumps(numbers, indent=1, default=float), encoding='utf-8')
    print(S.to_string(float_format=lambda v: f'{v:.4f}'))
    print('assets written to', out.resolve())


if __name__ == '__main__':
    main()
