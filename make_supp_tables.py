#!/usr/bin/env python3
"""Supplementary LaTeX tables for the CMPB manuscript (generated from result files)."""
from pathlib import Path

import pandas as pd

OUT = Path('manuscript_cmpb/tables')
BB = {'deit': ('results_multiseed_deit_5seeds', 'DeiT-Tiny'), 'resnet50': ('results_multiseed_resnet50', 'ResNet-50')}
NM = {'global-segfree': r'Global $-$ seg-free', 'fusion-global': r'Fusion $-$ global', 'lesion-global': r'Lesion $-$ global'}
EOL = r' \\'


def m(v):
    return f'{v:+.2f}'.replace('-', '$-$')


def write(name, lines):
    (OUT / name).write_text('\n'.join(lines) + '\n', encoding='utf-8')


t = [r'\begin{tabular}{@{}llrrrrr@{}}\toprule',
     r'Backbone & Contrast & Seed & Only first & Only second & McNemar $p$ & $p_\mathrm{Holm}$ (within seed)\\\midrule']
for d, n in BB.values():
    T = pd.read_csv(f'{d}/per_seed_tests.csv'); T = T[T.level == 'group']
    for _, r in T.iterrows():
        t.append(f'{n} & {NM[r.contrast]} & {r.seed} & {r.only_first} & {r.only_second} & {r.mcnemar_p:.3f} & '
                 f'{r.mcnemar_p_holm:.3f}' + EOL)
t.append(r'\bottomrule\end{tabular}'); write('tab_s_pertests.tex', t)

t = [r'\begin{tabular}{@{}llcccc@{}}\toprule',
     r'Backbone & Contrast & Seeds & $\Delta$ macro-F1 (pp) & 95\% CI (pp) & Ensemble correct /233\\\midrule']
for d, n in BB.values():
    P = pd.read_csv(f'{d}/seed_pooled.csv'); P = P[P.level == 'pid']
    for _, r in P.iterrows():
        t.append(f"{n} & {NM[r.contrast]} & {len(str(r.seeds).split(','))} & {m(100 * r.mean_seed_f1_diff)} & "
                 f"[{m(100 * r.ci_lo)}, {m(100 * r.ci_hi)}] & {r.ensemble_correct_first} vs {r.ensemble_correct_second}" + EOL)
t.append(r'\bottomrule\end{tabular}'); write('tab_s_pid.tex', t)

for bbkey, (msdir, bbname) in BB.items():
  D = pd.read_csv(f'{msdir}/deferral.csv')
  a, b = D[D.seed != 'compare@cov'], D[D.seed == 'compare@cov']
  t = [r'\begin{tabular}{@{}lcccc@{}}\toprule',
       r'Seed & Kept groups (coverage) & Disagreement deferral & Fusion max-prob & 3-representation ensemble max-prob\\\midrule']
  for _, r in a.iterrows():
      t.append(f'{r.seed} & {int(r.kept_units)} ({100 * r.coverage:.1f}\\%) & {int(r.kept_err_disagreement)} & '
               f'{int(r.kept_err_fusion_maxprob)} & {int(r.kept_err_rep_ensemble_maxprob)}' + EOL)
  t += [r'\midrule', r'Coverage & Global 3-seed ensemble & \multicolumn{3}{l}{3-representation ensembles, seeds 42 / 123 / 2026}\\\midrule']
  for _, r in b.iterrows():
      t.append(f'{100 * float(r.coverage):.0f}\\% & {int(r.global_3seed_ensemble)} & \\multicolumn{{3}}{{l}}{{'
               f'{int(r.rep_ensemble_seed42)} / {int(r.rep_ensemble_seed123)} / {int(r.rep_ensemble_seed2026)}}}' + EOL)
  t.append(r'\bottomrule\end{tabular}'); write(f'tab_s_deferral_{bbkey}.tex', t)
print('supplementary tables written')
