#!/usr/bin/env python3
"""Dataset, partition and control figures plus the control/leakage tables of the CMPB manuscript.

All values are read from the image cache, the saved fold assignments and results_controls/.

    .venv\\Scripts\\python.exe make_extra_figures.py --out manuscript_cmpb
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from make_paper_assets import style, sgn, INK, INK2, COLOR

CLS = ['Meningioma', 'Glioma', 'Pituitary']
CCOL = ['#257de0', '#f47230', '#00b894']
GA = Path('results_paper1_GROUPAWARE_seed42')
RS = Path('results_randsplit_seed42')
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8})


def save(fig, out, name):
    fig.savefig(out / 'figures' / f'{name}.pdf'); fig.savefig(out / 'figures' / f'{name}.png', dpi=300)
    plt.close(fig)


def dice(a, b):
    a, b = a > 0, b > 0
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def panel_label(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right', color=INK)


def examples(arr, out):
    """Two slices per class (different PIDs, median and upper-quartile tumour area) with the expert contour."""
    y, m, img, pid = arr['labels'], arr['masks'], arr['images'], arr['pids']
    area = m.reshape(len(m), -1).astype(bool).sum(1)
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.55))
    k = 0
    for c in range(3):
        ix = np.flatnonzero(y == c); ix = ix[np.argsort(area[ix])]
        chosen = []
        for q in (0.5, 0.8):
            j = int(q * (len(ix) - 1))
            while pid[ix[j]] in {pid[t] for t in chosen}:
                j += 1
            chosen.append(ix[j])
        for t in chosen:
            ax = axs[k]; k += 1
            ax.imshow(img[t], cmap='gray', vmin=0, vmax=255)
            ax.contour(m[t] > 0, levels=[0.5], colors=['#39ff14'], linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'{CLS[c]}', fontsize=7.5, color=CCOL[c])
            ax.text(4, 218, f'{100 * area[t] / m[t].size:.1f}% area', color='white', fontsize=6)
    fig.tight_layout(pad=0.3)
    save(fig, out, 'fig_dataset_examples')


def stats(arr, out):
    y, pid = arr['labels'], arr['pids'].astype(str)
    G = pd.read_csv(GA / 'GROUPAWARE_GROUP_ASSIGNMENTS.csv', dtype={'group_id': str})
    SC = pd.read_csv(GA / 'GROUPAWARE_SPLIT_COUNTS.csv')
    RC = pd.read_csv(RS / 'GROUPAWARE_SPLIT_COUNTS.csv')
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.15), gridspec_kw={'width_ratios': [1.05, 1.15, 1.15, 1.1]})
    # (a) slices, PIDs and groups per class
    ax = axs[0]
    npid = [len(set(pid[y == c])) for c in range(3)]
    ngrp = [int((G.class_index == c).sum()) for c in range(3)]
    nsl = [int((y == c).sum()) for c in range(3)]
    x = np.arange(3)
    ax.bar(x, nsl, color=CCOL, width=0.62)
    for i in range(3):
        ax.text(i, nsl[i] + 25, f'{nsl[i]}', ha='center', fontsize=6.5, color=INK)
    ax.set_xticks(x); ax.set_ylabel('Slices')
    ax.set_xticklabels([f'{c}\n{npid[i]} PID\n{ngrp[i]} grp' for i, c in enumerate(['Men.', 'Gli.', 'Pit.'])], fontsize=6.3)
    ax.set_ylim(0, max(nsl) * 1.12); style(ax); ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.grid(axis='x', visible=False)
    panel_label(ax, 'a')
    # (b) slices per group
    ax = axs[1]
    bins = np.arange(0, G.slices.max() + 5, 4)
    ax.hist([G.slices[G.class_index == c] for c in range(3)], bins=bins, stacked=True, color=CCOL, label=CLS)
    ax.set_xlabel('Slices per group'); ax.set_ylabel('Groups'); style(ax)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, fontsize=6, loc='upper right')
    panel_label(ax, 'b')
    # (c) group-aware test folds
    ax = axs[2]
    te = SC[SC.split == 'test'].sort_values('fold')
    bottom = np.zeros(5)
    for c in range(3):
        v = te[f'class_{c}_slices'].to_numpy(); ax.bar(te.fold, v, bottom=bottom, color=CCOL[c], width=0.65); bottom += v
    for f, (s, g) in enumerate(zip(te.slices, te.conservative_groups)):
        ax.text(f, s + 12, f'{g} grp', ha='center', fontsize=6, color=INK)
    ax.set_xticks(range(5)); ax.set_xticklabels([f'F{f}' for f in range(5)])
    ax.set_xlabel('Group-aware test fold'); ax.set_ylabel('Test slices'); ax.set_ylim(0, bottom.max() * 1.13)
    style(ax); ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.grid(axis='x', visible=False)
    panel_label(ax, 'c')
    # (d) identity leakage per fold
    ax = axs[3]
    rt = RC[RC.split == 'test'].sort_values('fold')
    leak = 100 * rt.test_slices_with_pid_in_train.astype(float) / rt.slices
    ax.bar(np.arange(5) - 0.18, leak, width=0.36, color='#f47230', label='Random')
    ax.bar(np.arange(5) + 0.18, np.zeros(5), width=0.36, color='#257de0', label='Group-aware')
    ax.plot(np.arange(5) + 0.18, np.zeros(5), 'o', ms=3, color='#257de0')
    ax.set_xticks(range(5)); ax.set_xticklabels([f'F{f}' for f in range(5)]); ax.set_ylim(0, 128); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Test slices whose PID\nis in training (%)'); ax.set_xlabel('Test fold')
    ax.legend(frameon=False, fontsize=5.6, loc='upper center', ncol=2, columnspacing=0.8, handlelength=1.0, borderaxespad=0.1)
    style(ax); ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.grid(axis='x', visible=False)
    panel_label(ax, 'd')
    fig.tight_layout(pad=0.4, w_pad=1.0)
    save(fig, out, 'fig_dataset_stats')
    return float(leak.mean())


def controls(arr, out):
    from run_groupaware_extended import MASK_PERM_SEED
    n = len(arr['masks'])
    perm = np.random.default_rng(MASK_PERM_SEED).permutation(n)
    for i in np.flatnonzero(perm == np.arange(n)):
        j = (i + 1) % n; perm[i], perm[j] = perm[j], perm[i]
    y, m, img = arr['labels'], arr['masks'], arr['images']
    d_all = np.array([dice(m[i], m[perm[i]]) for i in range(n)])
    same = float((y == y[perm]).mean())
    P = pd.read_csv('results_controls/shuffled_per_seed.csv')
    L = pd.read_csv('results_controls/leakage_per_seed.csv')
    fig = plt.figure(figsize=(7.4, 2.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.62, 1.25, 1.35])
    # (a) two examples: own mask (green) and assigned shuffled mask (magenta)
    area = m.reshape(n, -1).astype(bool).sum(1)
    cand = np.flatnonzero((area > np.percentile(area, 40)) & (area[perm] > np.percentile(area, 40)))
    picks = [cand[np.argmin(np.abs(d_all[cand] - np.median(d_all)))], cand[len(cand) // 2]]
    for k, t in enumerate(picks):
        ax = fig.add_subplot(gs[k, 0])
        ax.imshow(img[t], cmap='gray', vmin=0, vmax=255)
        ax.contour(m[t] > 0, levels=[0.5], colors=['#39ff14'], linewidths=0.8)
        ax.contour(m[perm[t]] > 0, levels=[0.5], colors=['#ff2bd6'], linewidths=0.8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(4, 22, CLS[y[t]], color='white', fontsize=5.8)
        ax.text(4, 214, f'Dice {d_all[t]:.2f}', color='white', fontsize=5.8)
        if k == 0:
            panel_label(ax, 'a')
    # (b) per-seed group macro-F1
    ax = fig.add_subplot(gs[:, 1])
    order = ['segfree', 'shuffled', 'global']; lab = {'segfree': 'Seg-free', 'shuffled': 'Shuffled\nmasks', 'global': 'True\nmasks'}
    col = {'segfree': COLOR['segfree'], 'shuffled': '#8a8a8a', 'global': COLOR['global']}
    mk = {42: 'o', 123: 's', 2026: '^'}
    for s in (42, 123, 2026):
        v = [100 * P[(P.arm == a) & (P.seed == s)].macro_f1.iloc[0] for a in order]
        ax.plot(range(3), v, '-', color='#cfcfcf', lw=1, zorder=1)
        ax.scatter(range(3), v, c=[col[a] for a in order], marker=mk[s], s=22, zorder=3, edgecolor='white', lw=0.4,
                   label=f'seed {s}')
    for i, a in enumerate(order):
        ax.plot([i - 0.22, i + 0.22], [100 * P[P.arm == a].macro_f1.mean()] * 2, color=INK, lw=1.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([lab[a] for a in order], fontsize=7)
    ax.set_ylabel('Group macro-F1 (%)'); ax.set_xlim(-0.5, 2.5); style(ax)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.grid(axis='x', visible=False)
    leg = ax.legend(frameon=False, fontsize=5.8, loc='lower right')
    for h in leg.legend_handles:
        h.set_color('#6b6b6b')
    panel_label(ax, 'b')
    # (c) leakage gap per seed
    ax = fig.add_subplot(gs[:, 2])
    S = pd.read_csv('results_controls/leakage_summary.csv')
    arms = ['segfree', 'global', 'fusion']; nm = {'segfree': 'Seg-free', 'global': 'Global', 'fusion': 'Fusion'}
    for i, a in enumerate(arms):
        r = S[S.arm == a].iloc[0]; lo, hi = [float(v) for v in r.slice_gap_ci_fixed.strip('[]').split(',')]
        ax.plot([lo, hi], [-i, -i], color=COLOR[a], lw=2.2, solid_capstyle='round', alpha=0.45)
        ax.plot(r.slice_gap_mean_pp, -i, 'D', color=COLOR[a], ms=5, zorder=3)
        for s in (42, 123, 2026):
            v = L[(L.arm == a) & (L.seed == s)].slice_gap_pp.iloc[0]
            ax.plot(v, -i + 0.22, mk[s], color=COLOR[a], ms=3.2, mfc='white', mew=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(-np.arange(3)); ax.set_yticklabels([nm[a] for a in arms]); ax.set_ylim(-2.5, 0.55)
    ax.set_xlabel('Slice-accuracy gap,\nrandom minus group-aware (pp)'); style(ax)
    panel_label(ax, 'c')
    fig.tight_layout(pad=0.4, w_pad=0.8)
    save(fig, out, 'fig_controls')
    return float(d_all.mean()), same


def rng(v):
    return f'{v.min()}' if v.min() == v.max() else f'{v.min()}--{v.max()}'


def tables(out):
    B = pd.read_csv('results_controls/shuffled_contrasts.csv')
    name = {'B1 global - shuffled': 'B1: true masks $-$ shuffled masks',
            'B2 shuffled - segfree': 'B2: shuffled masks $-$ seg-free',
            'ref global - segfree': 'Reference: true masks $-$ seg-free (same 3 seeds)'}
    t = [r'\begin{tabular}{@{}lccccc@{}}\toprule',
         r'Contrast (DeiT-Tiny, seeds 42, 123, 2026) & $\Delta$ (pp) & Per seed (pp) & 95\% CI, seeds fixed & 95\% CI, seeds random & Ensemble only first / only second ($p$)\\\midrule']
    for _, r in B.iterrows():
        t.append(f"{name[r.contrast]} & {sgn(f'{r.mean_pp:+.2f}')} & {sgn(r.per_seed_pp)} & "
                 + sgn(f'[{r.ci_fixed_lo:+.2f}, {r.ci_fixed_hi:+.2f}]') + ' & '
                 + sgn(f'[{r.ci_random_lo:+.2f}, {r.ci_random_hi:+.2f}]')
                 + f' & {int(r.ensemble_only_first)} / {int(r.ensemble_only_second)} ({r.ensemble_mcnemar_p:.2f}) \\\\')
    t.append(r'\bottomrule\end{tabular}')
    (out / 'tables' / 'tab_controls.tex').write_text('\n'.join(t) + '\n', encoding='utf-8')

    L = pd.read_csv('results_controls/leakage_per_seed.csv'); S = pd.read_csv('results_controls/leakage_summary.csv')
    SA = pd.read_csv('results_robustness/groupaware_slice_acc_by_seed.csv')
    nm = {'segfree': 'Seg-free global', 'global': 'Global', 'fusion': 'Fusion'}
    t = [r'\begin{tabular}{@{}lcccccccc@{}}\toprule',
         r' & \multicolumn{2}{c}{Slice accuracy (\%), mean} & \multicolumn{2}{c}{Slice gap (pp), 95\% CI} & Group-aware range, & \multicolumn{2}{c}{Correct groups /209} & Group macro-F1 gap (pp)\\',
         r'Arm (DeiT-Tiny) & Random & Group-aware & Seeds fixed & Seeds random & 5 seeds (\%) & Random & Group-aware & [95\% CI]\\\midrule']
    for a in ('segfree', 'global', 'fusion'):
        l = L[L.arm == a]; s = S[S.arm == a].iloc[0]; sa = 100 * SA[SA.arm == a].slice_acc
        t.append(f"{nm[a]} & {100 * l.slice_acc_random.mean():.2f} & {100 * l.slice_acc_group.mean():.2f} & "
                 + sgn(f'{s.slice_gap_mean_pp:+.2f} {s.slice_gap_ci_fixed}') + ' & ' + sgn(s.slice_gap_ci_random)
                 + f' & {sa.min():.2f}--{sa.max():.2f} & {rng(l.group_correct_random)} & {rng(l.group_correct_group)} & '
                 + sgn(f'{s.group_f1_gap_mean_pp:+.2f} {s.group_f1_gap_ci_fixed}') + ' \\\\')
    t.append(r'\bottomrule\end{tabular}')
    (out / 'tables' / 'tab_inflation.tex').write_text('\n'.join(t) + '\n', encoding='utf-8')
    print(B.to_string()); print(S.to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='manuscript_cmpb'); a = ap.parse_args()
    out = Path(a.out); (out / 'figures').mkdir(parents=True, exist_ok=True); (out / 'tables').mkdir(exist_ok=True)
    with np.load('data/cheng_224.npz', allow_pickle=False) as z:
        arr = {k: z[k] for k in ('images', 'masks', 'labels', 'pids')}
    workflow(out)
    examples(arr, out)
    leak = stats(arr, out)
    md, same = controls(arr, out)
    tables(out)
    supp_tables(out)
    print(f'random-split leak (mean over folds) {leak:.2f}%  shuffled-mask Dice to own mask {md:.3f}  same-class {same:.3f}')



def workflow(out):
    """Study workflow, one box per step (Figure 1 of the manuscript)."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.4, 2.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 38); ax.axis('off')
    fill = {'data': '#e8f1fc', 'split': '#fdeee4', 'model': '#e3f6f1', 'stat': '#fdf4dc'}
    edge = {'data': '#257de0', 'split': '#f47230', 'model': '#00b894', 'stat': '#c58a00'}

    def box(x, y, w, h, kind, title, body, num):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fill[kind],
                                    ec=edge[kind], lw=0.9))
        ax.text(x + 1.2, y + h - 1.4, f'{num}  {title}', fontsize=7.2, fontweight='bold', va='top', color=INK)
        ax.text(x + 1.2, y + h - 5.0, body, fontsize=6.1, va='top', color=INK, linespacing=1.35)

    def arrow(p, q, **kw):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=0.9, color=INK2,
                                     shrinkA=0, shrinkB=0, **kw))
    top, bot, h = 22.5, 1.0, 14.6
    box(0.5, top, 22, h, 'data', 'Public data', 'Cheng et al. CE-T1 release\n3,064 slices, 233 PIDs\nmeningioma 708, glioma 1,426,\npituitary 930; expert masks\nresized to 224 × 224', 1)
    box(25.5, top, 23, h, 'data', 'Identifier audit', '18 MR-number stems shared\nby 42 PID strings\nmerge each stem family\n= 209 conservative groups\n(upper bound on patients)', 2)
    box(51.5, top, 23, h, 'split', 'Group-aware folds', 'StratifiedKFold over groups\n(5 folds, split seed 42)\ntest f, validation (f+1) mod 5\n0% of test slices share a\nPID with training', 3)
    box(77.5, top, 22, h, 'split', 'References & controls', 'random slice split, training\nseeds 42/123/2026: 99.2%\nPID overlap; shuffled masks:\none fixed derangement\n(Dice 0.08 to the true mask)', '3b')
    box(0.5, bot, 22, h, 'model', 'Training', 'shared encoder + mask head\nDeiT-Tiny × 3–5 seeds\nResNet-50 (OS16) × 3 seeds\nCE + 0.5 (BCE + 0.5 Dice)\ncheckpoint: val. PID macro-F1', 4)
    box(25.5, bot, 23, h, 'model', 'Four arms', 'seg-free global (λ = 0)\nglobal token g\nlesion-pooled token ℓ\ngated fusion of g and ℓ\n(only the classifier input differs)', 5)
    box(51.5, bot, 23, h, 'stat', 'Aggregation & metrics', 'slice → PID → group mean\nprobability, then arg-max\nmacro-F1 (primary), AUC,\nECE, Brier, NLL, AURC, Dice\non 209 out-of-fold groups', 6)
    box(77.5, bot, 22, h, 'stat', 'Statistics', 'seed × group bootstrap\nhierarchical (seeds random)\n±2 pp equivalence margin\nensemble McNemar + Holm\npaired leakage bootstrap', 7)
    y1, y2 = top + h / 2, bot + h / 2
    for xa, xb in ((22.8, 25.2), (48.8, 51.2)):
        arrow((xa, y1), (xb, y1))
    arrow((74.8, y1), (77.2, y1))
    for xa, xb in ((22.8, 25.2), (48.8, 51.2), (74.8, 77.2)):
        arrow((xa, y2), (xb, y2))
    ym = (top + bot + h) / 2
    for x in (63, 88.5):
        ax.plot([x, x], [top - 0.3, ym], color=INK2, lw=0.9)
    ax.plot([11.5, 88.5], [ym, ym], color=INK2, lw=0.9)
    arrow((11.5, ym), (11.5, bot + h + 0.4))
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    save(fig, out, 'fig_workflow')




def supp_tables(out):
    L = pd.read_csv('results_controls/leakage_per_seed.csv')
    nm = {'segfree': 'Seg-free global', 'global': 'Global', 'fusion': 'Fusion'}
    t = [r'\begin{tabular}{@{}llcccccc@{}}\toprule',
         r'Arm & Seed & \multicolumn{2}{c}{Slice accuracy (\%)} & Slice gap (pp) & \multicolumn{2}{c}{Correct groups /209} & Group macro-F1 gap (pp)\\',
         r' & & Random & Group-aware & & Random & Group-aware & \\\midrule']
    for _, r in L.iterrows():
        t.append(f"{nm[r.arm]} & {r.seed} & {100 * r.slice_acc_random:.2f} & {100 * r.slice_acc_group:.2f} & "
                 + sgn(f'{r.slice_gap_pp:+.2f}') + f' & {r.group_correct_random} & {r.group_correct_group} & '
                 + sgn(f'{r.group_f1_gap_pp:+.2f}') + ' \\\\')
    t.append(r'\bottomrule\end{tabular}')
    (out / 'tables' / 'tab_s_leak_perseed.tex').write_text('\n'.join(t) + '\n', encoding='utf-8')
    P = pd.read_csv('results_controls/shuffled_per_seed.csv')
    nm2 = {'segfree': 'Seg-free global', 'shuffled': 'Global, shuffled masks', 'global': 'Global, true masks'}
    t = [r'\begin{tabular}{@{}lcccccc@{}}\toprule',
         r' & \multicolumn{3}{c}{Correct groups /209} & \multicolumn{3}{c}{Group macro-F1 (\%)}\\',
         r'Arm & 42 & 123 & 2026 & 42 & 123 & 2026\\\midrule']
    for a in ('segfree', 'shuffled', 'global'):
        q = P[P.arm == a].set_index('seed')
        t.append(f'{nm2[a]} & ' + ' & '.join(str(q.loc[s, "correct"]) for s in (42, 123, 2026)) + ' & '
                 + ' & '.join(f'{100 * q.loc[s, "macro_f1"]:.2f}' for s in (42, 123, 2026)) + ' \\\\')
    t.append(r'\bottomrule\end{tabular}')
    (out / 'tables' / 'tab_s_shuffled_perseed.tex').write_text('\n'.join(t) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
