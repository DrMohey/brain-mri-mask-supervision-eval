#!/usr/bin/env python3
"""Paper 1: strict 5-fold CV grouping all 18 ambiguous PID families.

Uses the user's existing *corrected strict deterministic* run_fusion_study_fixed.py.
No edits to MRI pixels, patient labels, model architecture, or train loop.
Outer/test and inner/val folds are disjoint at the *candidate family* level.
This is an exploratory conservative grouping, NOT a claim of confirmed identity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

# Must be set before any torch or cublas context is initialized.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

EXPECTED_SLICES = 3064
EXPECTED_RAW_PIDS = 233
EXPECTED_AMBIGUOUS_STEMS = 18
EXPECTED_AMBIGUOUS_PIDS = 42
EXPECTED_AMBIGUOUS_SLICES = 811
EXPECTED_CONSERVATIVE_GROUPS = 209
METHODS = ('global_only', 'lesion_only', 'adaptive_fusion')
PROTOCOL_ID = 'candidate_family_groupaware_stratified_5fold_v1'
BACKEND_PROTOCOL = 'stem'   # only for compatibility with unchanged runner argument choices


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path, data):
    path = Path(path)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def read_families(path):
    mapping, families = {}, {}
    with Path(path).open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        needed = {'mr_stem', 'possible_alias_ids', 'distinct_ids', 'total_slices'}
        if not needed <= set(reader.fieldnames or []):
            raise ValueError('Missing family CSV columns: ' + repr(sorted(needed-set(reader.fieldnames or []))))
        for row in reader:
            stem = row['mr_stem'].strip().upper()
            ids = [x.strip().upper() for x in row['possible_alias_ids'].split(';') if x.strip()]
            if not re.fullmatch(r'MR\d+', stem) or stem in families:
                raise ValueError('Unexpected or duplicate MR stem: ' + repr(stem))
            if len(ids) != len(set(ids)) or len(ids) != int(row['distinct_ids']):
                raise ValueError('Invalid member count for ' + stem)
            for pid in ids:
                if pid in mapping or not re.fullmatch(re.escape(stem) + r'[A-Z]?', pid):
                    raise ValueError('Invalid or duplicate PID: ' + pid)
                mapping[pid] = stem
            families[stem] = {'pids': sorted(ids), 'expected_slices': int(row['total_slices'])}
    if len(families) != EXPECTED_AMBIGUOUS_STEMS or len(mapping) != EXPECTED_AMBIGUOUS_PIDS:
        raise ValueError('Unexpected family/PID counts: expected 18/42')
    return families, mapping


def build_plan(arr, families, alias_mapping, seed, strict_source=True):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    pids = np.char.upper(np.char.strip(np.asarray(arr['pids']).astype(str)))
    labels = np.asarray(arr['labels'], dtype=np.int64)
    if len(pids) != len(labels):
        raise ValueError('PID and label vectors differ in length')
    if strict_source and (len(pids) != EXPECTED_SLICES or len(set(pids.tolist())) != EXPECTED_RAW_PIDS):
        raise ValueError('Expected full Cheng cache (3064 MRI, 233 original PIDs)')
    if not set(alias_mapping).issubset(set(pids.tolist())):
        raise ValueError('Not all 42 candidate PIDs are present in MRI cache')

    # Any PID explicitly listed as ambiguous joins its source candidate family;
    # all others retain their full unmodified PID as an independent group.
    # Strict checks below catch accidental omitted members of candidate families.
    candidate_stems = frozenset(families)
    for pid in set(pids.tolist()):
        m = re.fullmatch(r'(MR\d+)[A-Z]?', pid)
        if m and m.group(1) in candidate_stems and pid not in alias_mapping:
            raise ValueError(f'Missing potential family member from CSV: {pid}')

    groups = np.asarray([alias_mapping.get(pid, pid) for pid in pids.tolist()], dtype=str)
    distinct_groups = sorted(set(groups.tolist()))
    raw_pid_set = sorted(set(pids.tolist()))
    if strict_source and len(distinct_groups) != EXPECTED_CONSERVATIVE_GROUPS:
        raise ValueError(f'Expected 209 conservative groups; got {len(distinct_groups)}')
    if strict_source and int(np.sum(np.isin(pids, sorted(alias_mapping)))) != EXPECTED_AMBIGUOUS_SLICES:
        raise ValueError('Ambiguous PID image counts differ from 811; abort')
    for stem, details in families.items():
        total = int(np.sum(np.isin(pids, details['pids'])))
        if total != details['expected_slices']:
            raise ValueError(f'Family {stem}: expected {details["expected_slices"]} slices, got {total}')

    group_labels, group_stats = [], []
    for group in distinct_groups:
        ix = np.flatnonzero(groups == group)
        lab = np.unique(labels[ix])
        if len(lab) != 1:
            raise ValueError(f'Group {group} has inconsistent class labels {lab}')
        group_labels.append(int(lab[0]))
        group_stats.append({'group_id': group, 'class_index': int(lab[0]),
                            'slices': int(len(ix)), 'raw_pid_count': int(len(set(pids[ix].tolist()))),
                            'raw_pids': ';'.join(sorted(set(pids[ix].tolist()))),
                            'candidate_family': bool(group in candidate_stems)})

    # Stratify by independent conservative GROUPS rather than correlated slices;
    # group-label fold counts remain balanced even with many slices per group.
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    group_folds = np.empty(len(distinct_groups), dtype=np.int64)
    for fold, (_, test_group_ix) in enumerate(outer.split(distinct_groups, group_labels)):
        group_folds[test_group_ix] = fold
    fold_lookup = dict(zip(distinct_groups, group_folds.tolist()))
    for row in group_stats:
        row['test_fold'] = fold_lookup[row['group_id']]

    test_memberships = np.asarray([fold_lookup[g] for g in groups.tolist()], dtype=np.int8)
    folds, counts = {}, []
    for fold in range(5):
        # Rotating validation is selected BEFORE training, never from test performance.
        val_fold = (fold+1) % 5
        te = np.flatnonzero(test_memberships == fold)
        va = np.flatnonzero(test_memberships == val_fold)
        tr = np.flatnonzero((test_memberships != fold) & (test_memberships != val_fold))
        folds[fold] = (tr, va, te)
        idx_arrays = (tr, va, te)
        group_sets = [set(groups[ix].tolist()) for ix in idx_arrays]
        pid_sets = [set(pids[ix].tolist()) for ix in idx_arrays]
        for i, j in ((0,1),(0,2),(1,2)):
            if group_sets[i] & group_sets[j] or pid_sets[i] & pid_sets[j]:
                raise RuntimeError(f'Fold {fold}: GROUP/PID LEAKAGE detected!')
        all_ix = np.concatenate(idx_arrays)
        if not np.array_equal(np.sort(all_ix), np.arange(len(pids))):
            raise RuntimeError(f'Fold {fold}: missing or duplicated slice rows')
        for name, ix in zip(('train','val','test'),idx_arrays):
            if set(labels[ix].tolist()) != {0,1,2}:
                raise RuntimeError(f'Fold {fold}/{name}: missing tumor class')
            counts.append({'fold':fold, 'split':name, 'slices':len(ix),
                           'raw_pids':len(set(pids[ix].tolist())),
                           'conservative_groups':len(set(groups[ix].tolist())),
                           **{f'class_{c}_slices':int(np.sum(labels[ix]==c)) for c in range(3)},
                           **{f'class_{c}_groups':len(set(groups[ix][labels[ix]==c].tolist())) for c in range(3)}})
    # Every MRI, original PID, and conservative grouping unit tested exactly ONCE.
    test_ix = np.concatenate([folds[f][2] for f in range(5)])
    if not np.array_equal(np.sort(test_ix), np.arange(len(pids))):
        raise RuntimeError('Outer test folds do not cover all 3064 MRI exactly once')
    n_test_pids = sum(len(set(pids[folds[f][2]].tolist())) for f in range(5))
    n_test_groups = sum(len(set(groups[folds[f][2]].tolist())) for f in range(5))
    if n_test_pids != len(raw_pid_set) or n_test_groups != len(distinct_groups):
        raise RuntimeError('Not exactly one outer test appearance per PID/group')
    return folds, group_stats, counts, dict(zip(raw_pid_set,[alias_mapping.get(p,p) for p in raw_pid_set]))


def write_csv(path, rows):
    if not rows:
        raise ValueError('Nothing to write to ' + str(path))
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_runner(runner_path):
    if not runner_path.is_file():
        raise FileNotFoundError('Existing strict runner missing: ' + str(runner_path))
    src = runner_path.read_text(encoding='utf-8')
    src_nospace = re.sub(r'\s+', '', src)
    if 'torch.use_deterministic_algorithms(True,warn_only=True)' in src_nospace:
        raise RuntimeError('Runner allows nondeterministic kernels (warn_only=True). Fix it before training!')
    if not re.search(r'torch\.use_deterministic_algorithms\(\s*True\s*(?:,\s*warn_only\s*=\s*False\s*)?\)',src):
        raise RuntimeError('Cannot verify strict deterministic torch operation: expected warn_only=False')
    if 'from checkpoint_policy import checkpoint_decision, POLICY_VERSION' not in src:
        raise RuntimeError('Not the expected V2 fixed checkpoint runner')


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--cache', default='data/cheng_224.npz')
    p.add_argument('--candidate-families', default='candidate_id_families.csv')
    p.add_argument('--output', default='results_paper1_GROUPAWARE_seed42')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=9)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', choices=['cuda','cpu','auto'], default='cuda')
    p.add_argument('--occlusion-samples', type=int, default=60)
    p.add_argument('--occlusion-repeats', type=int, default=5)
    p.add_argument('--bootstrap', type=int, default=3000, help='Post-run group unit resamples, not training.')
    p.add_argument('--dry-run', action='store_true', help='Create/check group splits; do not import torch or train.')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    project = Path.cwd()
    cache = Path(args.cache).resolve()
    candidate = Path(args.candidate_families).resolve()
    runner_file = project/'run_fusion_study_fixed.py'
    if not cache.is_file() or not candidate.is_file():
        raise FileNotFoundError(f'Missing cache or candidate file: {cache} | {candidate}')
    if os.getenv('PYTHONHASHSEED') != str(args.seed):
        raise RuntimeError(f'Set PYTHONHASHSEED={args.seed} in PowerShell before launching Python')
    if os.getenv('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching Python')
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0 or args.bootstrap<0:
        raise ValueError('Invalid training/bootstrap parameters')
    check_runner(runner_file)
    import numpy as np
    # Read only the NPZ using NumPy in dry-run; no CUDA/torch initialization.
    with np.load(cache, allow_pickle=False) as npz:
        arr = {key:npz[key] for key in npz.files}
    if str(arr.get('kind',''))=='synthetic':
        raise ValueError('Synthetic cache not permitted for scientific experiment')
    families, aliases = read_families(candidate)
    folds, group_rows, split_rows, pid_to_group = build_plan(arr, families, aliases, args.seed)
    out=Path(args.output).resolve()
    manifest = {
        'study':'PAPER1_CONSERVATIVE_GROUP_AWARE_SENSITIVITY',
        'protocol':PROTOCOL_ID,
        'protocol_note':'NEW stratified folds, not original cvind.mat official folds',
        'identity_note':'The 209 conservative groups ARE NOT verified distinct physical patients',
        'fold_construction':'StratifiedKFold on unique candidate-family groups, 5 folds, seed fixed',
        'validation_fold':'(test_fold+1) modulo 5; other 3 folds train',
        'dataset_images':len(arr['pids']), 'original_raw_pids':len(set(np.asarray(arr['pids']).astype(str).tolist())),
        'conservative_groups':len(group_rows),
        'ambiguous_candidate_families':len(families),'candidate_alias_pids':len(aliases),
        'all_slices_retained':True,
        'cache_sha256':sha256(cache), 'families_sha256':sha256(candidate),
        'runner_sha256':sha256(runner_file),
        'training':{k:v for k,v in vars(args).items() if k not in ('dry_run','output','candidate_families','cache','bootstrap')},
        'seed':args.seed, 'checkpoints':'patient_macro_f1_then_validation_ce_v2',
        'method_names':list(METHODS),
    }
    manifestfile=out/'GROUPAWARE_MANIFEST.json'
    if out.exists():
        if manifestfile.is_file():
            old=json.loads(manifestfile.read_text(encoding='utf-8'))
            if old!=manifest:
                raise RuntimeError('Output exists from DIFFERENT cache/families/runner/settings. Choose a new --output folder')
        elif any(out.iterdir()):
            raise RuntimeError('Output folder already nonempty without matching manifest')
    out.mkdir(parents=True,exist_ok=True)
    dump_json(manifestfile,manifest)
    write_csv(out/'GROUPAWARE_GROUP_ASSIGNMENTS.csv',group_rows)
    write_csv(out/'GROUPAWARE_SPLIT_COUNTS.csv',split_rows)
    write_csv(out/'GROUPAWARE_PID_MAPPING.csv',[{'raw_pid':pid,'conservative_group_id':grp}
                                                for pid,grp in sorted(pid_to_group.items())])
    print('GROUP-AWARE PREFLIGHT PASSED: total slices',len(arr['pids']),
          '| raw PIDs',len(pid_to_group),'| conservative groups',len(group_rows),flush=True)
    for row in split_rows:
        print(f"fold={row['fold']} {row['split']:5s} slices={row['slices']:4d} rawPIDs={row['raw_pids']:3d} conservativeGroups={row['conservative_groups']:3d}",flush=True)
    if args.dry_run:
        print('DRY-RUN COMPLETE. No model training performed. Output:',out)
        return

    import run_fusion_study_fixed as runner
    original_read_cache=runner.read_cache
    original_splitter=runner.experimental_splits
    def cached_read(path):
        if Path(path).resolve()!=cache:
            raise RuntimeError('Runner tried to use a different MRI cache')
        return arr
    def groupaware_split(a, protocol, fold, folds: int, seed: int, cvind_path):
        if protocol!=BACKEND_PROTOCOL or folds!=5 or seed!=args.seed or fold not in range(5):
            raise RuntimeError('Unexpected fold/protocol/seed in runner')
        return folds_plan[fold]
    folds_plan=folds
    runner.read_cache=cached_read
    runner.experimental_splits=groupaware_split
    run_argv = [str(runner_file), '--cache',str(cache),
               '--split-protocol', BACKEND_PROTOCOL,
               '--method','all','--all-folds',
               '--epochs',str(args.epochs),'--patience',str(args.patience),
               '--batch-size',str(args.batch_size),'--workers',str(args.workers),
               '--seed',str(args.seed),'--device',args.device,
               '--occlusion-samples',str(args.occlusion_samples),
               '--occlusion-repeats',str(args.occlusion_repeats),
               '--deterministic','--output',str(out)]
    prev_argv=sys.argv[:]
    sys.argv=run_argv
    try:
        runner.main()
    finally:
        sys.argv=prev_argv
        runner.read_cache=original_read_cache
        runner.experimental_splits=original_splitter
    resultdir=out/('real_'+BACKEND_PROTOCOL)
    metric_files=sorted(resultdir.glob('*/fold*/metrics.json'))
    if len(metric_files)!=15:
        raise RuntimeError(f'Incomplete experiment: expected 15 metrics.json, found {len(metric_files)}')
    annotated=[]
    for path in metric_files:
        score=json.loads(path.read_text(encoding='utf-8'))
        score['split_protocol']=PROTOCOL_ID
        score['conservative_group_count']=len(group_rows)
        score['source_manifest_sha256']=sha256(manifestfile)
        dump_json(path,score)
        annotated.append(score)
    dump_json(resultdir/'summary.json',annotated)
    from evaluate_groupaware_results import analyse
    analyse(out, resultdir, pid_to_group, n_bootstrap=args.bootstrap, seed=args.seed+9001)
    print('FULL 15 RUNS FINISHED. Group-aware OOF evaluation and group-level paired tests saved in',out,flush=True)

if __name__=='__main__':
    main()
