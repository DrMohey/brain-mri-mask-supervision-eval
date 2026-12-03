#!/usr/bin/env python3
"""Extended conservative group-aware runs for the ESWA revision.

Reuses the frozen fold builder of run_paper1_conservative_groupaware.py and the
frozen strict runner run_fusion_study_fixed.py WITHOUT modifying either. Adds:

  --split-seed  seed of the group-aware fold construction (default 42, i.e. the
                SAME 5 partitions as the published seed-42 run). The training
                seed (--seed) then varies only initialisation/shuffling, so
                multi-seed results measure training variability, not partition
                variability.
  --methods     subset of global_only, lesion_only, adaptive_fusion
  --seg-weight  auxiliary mask-loss weight; 0 with global_only gives the
                segmentation-free (classification-only) DeiT-Tiny baseline.

Examples (PowerShell, project root):
  $env:CUBLAS_WORKSPACE_CONFIG=':4096:8'; $env:PYTHONHASHSEED='42'
  .venv\\Scripts\\python.exe run_groupaware_extended.py --seed 42 --methods global_only --seg-weight 0 --output results_rev_segfree_seed42
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import run_paper1_conservative_groupaware as frozen  # noqa: E402

METHODS = frozen.METHODS
MASK_PERM_SEED = 20261203  # fixed before any shuffled-mask run (PREDECLARED_ANALYSIS_PLAN.md, addendum 3)


def random_slice_plan(arr, seed):
    """Naive split used by much of the literature: slices are stratified by class and
    assigned to 5 folds at random, so slices of one patient can fall in train and test.
    Validation = fold (test+1) mod 5, as in the group-aware protocol."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    labels = np.asarray(arr['labels']).astype(int); pids = np.asarray(arr['pids']).astype(str)
    member = np.empty(len(labels), dtype=int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(labels, labels)):
        member[te] = f
    folds, rows = {}, []
    for f in range(5):
        te = np.flatnonzero(member == f); va = np.flatnonzero(member == (f + 1) % 5)
        tr = np.flatnonzero((member != f) & (member != (f + 1) % 5))
        folds[f] = (tr, va, te)
        shared = set(pids[te]) & set(pids[tr])
        for name, ix in zip(('train', 'val', 'test'), (tr, va, te)):
            rows.append({'fold': f, 'split': name, 'slices': len(ix), 'raw_pids': len(set(pids[ix])),
                         'conservative_groups': -1,
                         'test_pids_also_in_train': len(shared) if name == 'test' else '',
                         'test_slices_with_pid_in_train': int(np.isin(pids[te], list(shared)).sum()) if name == 'test' else ''})
    return folds, rows


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', default='data/cheng_224.npz')
    p.add_argument('--candidate-families', default='candidate_id_families.csv')
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=42, help='training seed')
    p.add_argument('--split-seed', type=int, default=42, help='group-aware fold construction seed')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--seg-weight', type=float, default=0.5)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=9)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', choices=['cuda', 'cpu', 'auto'], default='cuda')
    p.add_argument('--occlusion-samples', type=int, default=60)
    p.add_argument('--occlusion-repeats', type=int, default=5)
    p.add_argument('--backbone', choices=['deit', 'resnet50'], default='deit',
                   help='deit = frozen DeiT-Tiny path; resnet50 = CNN encoder (src/cnn_backbone.py)')
    p.add_argument('--no-pretrained', action='store_true', help='SMOKE TESTS ONLY')
    p.add_argument('--split-mode', choices=['group', 'random_slice'], default='group',
                   help='group = conservative group-aware folds (default); random_slice = naive stratified '
                        'slice-level 5-fold split that ignores patient identity (leakage reference only)')
    p.add_argument('--mask-control', choices=['none', 'shuffled'], default='none',
                   help='shuffled = every image is paired with the expert mask of another image (one fixed '
                        'permutation over the whole dataset, independent of class and of the training seed). '
                        'Control for "any extra dense loss" vs "tumour-specific supervision". Test Dice is then meaningless.')
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if os.getenv('PYTHONHASHSEED') != str(a.seed):
        raise RuntimeError(f"Set $env:PYTHONHASHSEED='{a.seed}' in PowerShell before launching Python")
    if os.getenv('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError("Set $env:CUBLAS_WORKSPACE_CONFIG=':4096:8' before launching Python")
    if a.seg_weight < 0:
        raise ValueError('--seg-weight must be >= 0')
    project = Path.cwd()
    cache = Path(a.cache).resolve(); candidate = Path(a.candidate_families).resolve()
    runner_file = project / 'run_fusion_study_fixed.py'
    frozen.check_runner(runner_file)
    import numpy as np
    with np.load(cache, allow_pickle=False) as npz:
        arr = {k: npz[k] for k in npz.files}
    mask_perm_sha = None
    if a.mask_control == 'shuffled':
        perm = np.random.default_rng(MASK_PERM_SEED).permutation(len(arr['masks']))
        for i in np.flatnonzero(perm == np.arange(len(perm))):  # no image keeps its own mask
            j = (i + 1) % len(perm); perm[i], perm[j] = perm[j], perm[i]
        assert not (perm == np.arange(len(perm))).any()
        arr['masks'] = arr['masks'][perm]
        import hashlib
        mask_perm_sha = hashlib.sha256(perm.astype(np.int64).tobytes()).hexdigest()
        print(f'MASK CONTROL: shuffled masks, permutation seed {MASK_PERM_SEED}, '
              f'{int((perm == np.arange(len(perm))).sum())} fixed points', flush=True)
    families, aliases = frozen.read_families(candidate)
    folds, group_rows, split_rows, pid_to_group = frozen.build_plan(arr, families, aliases, a.split_seed)
    if a.split_mode == 'random_slice':
        folds, split_rows = random_slice_plan(arr, a.split_seed)

    out = Path(a.output).resolve()
    manifest = {
        'study': 'ESWA_REVISION_GROUPAWARE_EXTENDED',
        'protocol': frozen.PROTOCOL_ID, 'split_seed': a.split_seed, 'training_seed': a.seed,
        'methods': a.methods, 'seg_weight': a.seg_weight,
        'segmentation_free': a.seg_weight == 0,
        'identity_note': 'The 209 conservative groups ARE NOT verified distinct physical patients',
        'cache_sha256': frozen.sha256(cache), 'families_sha256': frozen.sha256(candidate),
        'runner_sha256': frozen.sha256(runner_file),
        # backbone/no_pretrained are left out at their defaults so manifests of
        # earlier DeiT runs stay byte-identical and those runs still resume.
        'training': {k: v for k, v in vars(a).items()
                     if k not in ('dry_run', 'output', 'backbone', 'no_pretrained', 'split_mode', 'mask_control')},
        'checkpoints': 'patient_macro_f1_then_validation_ce_v2',
    }
    if a.split_mode != 'group':
        manifest['split_mode'] = a.split_mode
        manifest['protocol'] = 'naive_stratified_slice_5fold_LEAKY_reference'
    if a.backbone != 'deit':
        manifest['backbone'] = a.backbone
        manifest['backbone_module_sha256'] = frozen.sha256(project / 'src' / 'cnn_backbone.py')
    if a.no_pretrained:
        manifest['pretrained'] = False
    if a.mask_control != 'none':
        manifest['mask_control'] = a.mask_control
        manifest['mask_permutation_seed'] = MASK_PERM_SEED
        manifest['mask_permutation_sha256'] = mask_perm_sha
    mf = out / 'EXTENDED_MANIFEST.json'
    if mf.is_file() and json.loads(mf.read_text(encoding='utf-8')) != manifest:
        raise RuntimeError('Output exists with DIFFERENT settings. Choose a new --output folder')
    out.mkdir(parents=True, exist_ok=True)
    frozen.dump_json(mf, manifest)
    frozen.write_csv(out / 'GROUPAWARE_GROUP_ASSIGNMENTS.csv', group_rows)
    frozen.write_csv(out / 'GROUPAWARE_SPLIT_COUNTS.csv', split_rows)
    frozen.write_csv(out / 'GROUPAWARE_PID_MAPPING.csv',
                     [{'raw_pid': p, 'conservative_group_id': g} for p, g in sorted(pid_to_group.items())])
    print(f'PREFLIGHT OK | split_seed={a.split_seed} training_seed={a.seed} methods={a.methods} '
          f'seg_weight={a.seg_weight} | groups={len(group_rows)}', flush=True)
    for r in split_rows:
        print(f"fold={r['fold']} {r['split']:5s} slices={r['slices']:4d} rawPIDs={r['raw_pids']:3d} "
              f"groups={r['conservative_groups']:3d}", flush=True)
    if a.dry_run:
        print('DRY-RUN COMPLETE. No training performed.'); return

    # A fold interrupted by a shutdown leaves best.pt without metrics.json and the
    # frozen runner refuses to continue. Move such folders aside (never delete) so
    # the fold restarts from scratch with the same seed.
    import shutil, time
    for m in a.methods:
        for k in range(5):
            fd = out / 'real_stem' / m / f'fold{k}'
            if fd.is_dir() and any(fd.iterdir()) and not (fd / 'metrics.json').is_file():
                dest = out / '_interrupted' / f'{m}_fold{k}_{time.strftime("%Y%m%d-%H%M%S")}'
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(fd), str(dest))
                print(f'Moved interrupted fold {fd} -> {dest}; it will be retrained.', flush=True)

    import run_fusion_study_fixed as runner
    orig_read, orig_split = runner.read_cache, runner.experimental_splits

    def cached_read(path):
        if Path(path).resolve() != cache:
            raise RuntimeError('Runner tried to use a different MRI cache')
        return arr

    plan = folds

    def groupaware_split(_a, protocol, fold, folds, seed, cvind_path):
        if protocol != frozen.BACKEND_PROTOCOL or folds != 5 or fold not in range(5):
            raise RuntimeError('Unexpected fold/protocol in runner')
        return plan[fold]

    runner.read_cache, runner.experimental_splits = cached_read, groupaware_split
    orig_model = runner.LesionAwareFusionViT
    if a.backbone != 'deit':
        from src.cnn_backbone import make_cnn_factory
        runner.LesionAwareFusionViT = make_cnn_factory(a.backbone)
    try:
        for m in a.methods:
            sys.argv = [str(runner_file), '--cache', str(cache), '--split-protocol', frozen.BACKEND_PROTOCOL,
                        '--method', m, '--all-folds', '--epochs', str(a.epochs), '--patience', str(a.patience),
                        '--batch-size', str(a.batch_size), '--workers', str(a.workers), '--seed', str(a.seed),
                        '--seg-weight', str(a.seg_weight), '--device', a.device,
                        '--occlusion-samples', str(a.occlusion_samples),
                        '--occlusion-repeats', str(a.occlusion_repeats),
                        '--deterministic', '--output', str(out)] + (['--no-pretrained'] if a.no_pretrained else [])
            runner.main()
    finally:
        runner.read_cache, runner.experimental_splits = orig_read, orig_split
        runner.LesionAwareFusionViT = orig_model
    if a.backbone != 'deit':
        # The runner records its own --backbone string ('deit'); record the real encoder.
        for path in (out / 'real_stem').glob('*/fold*/metrics.json'):
            score = json.loads(path.read_text(encoding='utf-8'))
            score['backbone_actual'] = a.backbone
            frozen.dump_json(path, score)
    n = len(list((out / 'real_stem').glob('*/fold*/metrics.json')))
    print(f'FINISHED: {n} fold runs saved in {out}', flush=True)


if __name__ == '__main__':
    main()
