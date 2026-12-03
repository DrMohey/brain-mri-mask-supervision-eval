#!/usr/bin/env python3
"""Assemble the public code-and-results release in release/<REPO>/ (re-runnable; it overwrites the folder).

Copies code, run scripts, the analysis plan, the identifier-family file and, for every run used in the paper,
the lightweight outputs (metrics, predictions, split indices, histories). Excludes MRI data, checkpoints and
images. Absolute local paths inside text outputs are replaced by '.'.

    .venv\\Scripts\\python.exe build_release.py
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = 'brain-mri-mask-supervision-eval'
DST = ROOT / 'release' / REPO

CODE = ['run_fusion_study_fixed.py', 'run_paper1_conservative_groupaware.py', 'run_groupaware_extended.py',
        'checkpoint_policy.py', 'fusion_interventions.py', 'evaluate_groupaware_results.py',
        'prepare_data.py', 'download_figshare.py',
        'analyze_step1_reliability.py', 'analyze_multiseed.py', 'analyze_robustness.py', 'analyze_controls.py', 'analyze_interaction.py',
        'analyze_split_inflation.py', 'export_checkpoint_inference.py', 'compare_runs.py',
        'make_paper_assets.py', 'make_extra_figures.py', 'make_supp_tables.py', 'build_release.py',
        'RUN_GROUPAWARE_PAPER1.ps1', 'RUN_REVISION_EXPERIMENTS.ps1', 'RUN_EXTRA_SEEDS.ps1',
        'RUN_RESNET_EXPERIMENTS.ps1', 'RUN_RANDOM_SPLIT.ps1', 'RUN_CONTROLS.ps1',
        'PREDECLARED_ANALYSIS_PLAN.md', 'candidate_id_families.csv']
SRC = ['__init__.py', 'data.py', 'official_splits.py', 'eval.py', 'plots.py', 'new_study_data.py',
       'new_study_evaluation.py', 'lesion_supervised.py', 'lesion_fusion.py', 'cnn_backbone.py']
SEEDS5, SEEDS3 = (42, 123, 2026, 7, 314), (42, 123, 2026)
RUNS = (['results_paper1_GROUPAWARE_seed42']
        + [f'results_rev_seed{s}' for s in SEEDS5 if s != 42]
        + [f'results_rev_segfree_seed{s}' for s in SEEDS5]
        + [f'results_resnet_seed{s}' for s in SEEDS3] + [f'results_resnet_segfree_seed{s}' for s in SEEDS3]
        + [f'results_randsplit_seed{s}' for s in SEEDS3] + [f'results_randsplit_segfree_seed{s}' for s in SEEDS3]
        + [f'results_shufmask_seed{s}' for s in SEEDS3])
RUN_TOP = ['EXTENDED_MANIFEST.json', 'GROUPAWARE_GROUP_ASSIGNMENTS.csv', 'GROUPAWARE_SPLIT_COUNTS.csv',
           'GROUPAWARE_PID_MAPPING.csv', 'MANIFEST.json', 'PAPER1_MANIFEST.json']
FOLD_FILES = ['metrics.json', 'slice_predictions.csv', 'patient_predictions.csv', 'history.json',
              'split_indices.npz', 'checkpoint_summary.json', 'mask_predictions_metrics.csv']
AGG = ['results_multiseed_deit_5seeds', 'results_multiseed_resnet50', 'results_robustness', 'results_split_inflation',
       'results_controls', 'results_step1_inference_groupaware', 'results_step1_reliability']
TEXT = {'.json', '.csv', '.md', '.txt', '.py', '.ps1', '.log'}
PATH_RE = re.compile(re.escape(str(ROOT)).replace(r'\\\\', r'[\\\\/]+'), re.I)


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in TEXT:
        txt = src.read_text(encoding='utf-8', errors='strict')
        txt = PATH_RE.sub('.', txt.replace(str(ROOT).replace('\\', '\\\\'), '.'))
        dst.write_text(txt, encoding='utf-8')
    else:
        shutil.copy2(src, dst)


def main():
    if DST.exists():  # clear old content but keep the git history
        for p in DST.iterdir():
            if p.name == '.git':
                continue
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    missing = []
    for f in CODE:
        copy(ROOT / f, DST / f)
    for f in SRC:
        copy(ROOT / 'src' / f, DST / 'src' / f)
    for run in RUNS:
        rd = ROOT / run
        if not rd.is_dir():
            missing.append(run); continue
        for f in RUN_TOP:
            if (rd / f).is_file():
                copy(rd / f, DST / 'runs' / run / f)
        for fd in sorted((rd / 'real_stem').glob('*/fold*')):
            if not (fd / 'metrics.json').is_file():
                continue
            for f in FOLD_FILES:
                if (fd / f).is_file():
                    copy(fd / f, DST / 'runs' / run / 'real_stem' / fd.parent.name / fd.name / f)
    for agg in AGG:
        for p in (ROOT / agg).rglob('*'):
            if p.is_file() and p.suffix.lower() in {'.csv', '.json'}:
                copy(p, DST / 'aggregate' / p.relative_to(ROOT))
    for f in ('README.md', 'LICENSE', 'CITATION.cff', 'requirements.txt', '.gitignore'):
        copy(ROOT / 'release_templates' / f, DST / f)
    leftovers = [p for p in DST.rglob('*') if p.is_file() and p.suffix.lower() in TEXT
                 and re.search(r'[A-Za-z]:[\\/]+(Users|Data)[\\/]', p.read_text(encoding='utf-8', errors='ignore'))]
    size = sum(p.stat().st_size for p in DST.rglob('*') if p.is_file()) / 2**20
    n = sum(1 for p in DST.rglob('*') if p.is_file())
    print(f'release: {DST}  files={n}  size={size:.1f} MiB')
    print('runs not found yet (re-run this script when they finish):', missing or 'none')
    print('files still containing an absolute Windows path:', [str(p.relative_to(DST)) for p in leftovers] or 'none')


if __name__ == '__main__':
    main()
