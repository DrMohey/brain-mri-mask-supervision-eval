"""Correct, patient-disjoint CV protocols for Cheng's 3,064-slice MRI dataset.

Never match cvind.mat to lexicographically sorted cache rows. cvind[i] maps to
original filename f'{i+1}.mat', irrespective of cache row order.
"""
from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def id_stem(pid: str) -> str:
    """Conservative *sensitivity grouping*, NOT assertion of patient identity."""
    m = re.fullmatch(r"(MR\d+)[A-Z]?", str(pid))
    return m.group(1) if m else str(pid)


def original_file_number(source: str) -> int:
    # Works on paths stored on Windows (backslashes) and Linux (slashes).
    match = re.search(r"(?:^|[/\\])(\d+)\.mat$", str(source).strip(), flags=re.I)
    if not match:
        raise ValueError(f"Original numbered MRI filename was not found in cache sources: {source!r}")
    return int(match.group(1))


def official_fold_ids(arrays: dict, cvind_path: str | Path) -> np.ndarray:
    if 'sources' not in arrays:
        raise ValueError("Official CV requires cache['sources']; regenerate cache from original .mat files")
    with h5py.File(cvind_path, 'r') as f:
        if 'cvind' not in f:
            raise ValueError("File lacks the 'cvind' field expected in official MATLAB/HDF5 dataset")
        official = np.asarray(f['cvind']).reshape(-1)
    if len(official) != 3064 or not np.isin(official, [1, 2, 3, 4, 5]).all():
        raise ValueError("Official cvind must contain 3064 fold assignments, numbered 1..5")
    ids = np.array([original_file_number(s) for s in arrays['sources'].astype(str)], dtype=np.int64)
    if len(ids) != 3064 or not np.array_equal(np.sort(ids), np.arange(1, 3065)):
        raise ValueError("Cache source names must enumerate each original filename 1.mat..3064.mat exactly once")
    return official[ids - 1].astype(np.int8)


def _inner_validation(labels: np.ndarray, pids: np.ndarray, candidate: np.ndarray,
                      seed: int, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Patient-group independent validation, drawn strictly inside outer train indices."""
    group_names = groups[candidate]
    if len(set(group_names.tolist())) < 4:
        raise ValueError("Not enough training groups for grouped validation")
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 11)
    # Choose first valid split. No peeking at held-out test data for model selection.
    for tr_rel, va_rel in inner.split(np.zeros(len(candidate)), labels[candidate], group_names):
        tr, va = candidate[tr_rel], candidate[va_rel]
        if len(np.unique(labels[tr])) == 3 and len(np.unique(labels[va])) == 3:
            return tr, va
    raise ValueError("Unable to make 3-class training and validation folds without sharing patient groups")


def _verify(labels, pids, groups, tr, va, te):
    for name, indices in [('train', tr), ('val', va), ('test', te)]:
        if not len(indices):
            raise ValueError(name + ' has no samples')
        if len(set(labels[indices].tolist())) != 3:
            raise ValueError(name + ' must contain all 3 tumor classes')
    assert len(np.unique(np.concatenate([tr, va, te]))) == len(labels), 'Missing/duplicate split rows'
    group_sets = [set(groups[ix].tolist()) for ix in (tr, va, te)]
    if any(group_sets[i] & group_sets[j] for i, j in [(0,1),(0,2),(1,2)]):
        raise ValueError('Patient-group leakage between train, validation, and test')
    pid_sets = [set(pids[ix].tolist()) for ix in (tr, va, te)]
    if any(pid_sets[i] & pid_sets[j] for i, j in [(0,1),(0,2),(1,2)]):
        raise ValueError('Exact patient PID leakage between splits')


def experimental_splits(arrays: dict, protocol='grouped', fold=0, folds=5, seed=42,
                        cvind_path='data/original_zips/cvind.mat'):
    labels = np.asarray(arrays['labels'], dtype=np.int64)
    pids = arrays['pids'].astype(str)
    if protocol not in ('grouped','official','stem'):
        raise ValueError('Unknown split protocol')
    if folds != 5 and protocol == 'official':
        raise ValueError('Official Cheng cvind contains exactly five folds')
    groups = np.asarray([id_stem(pid) for pid in pids]) if protocol == 'stem' else pids
    if protocol == 'official':
        assignments = official_fold_ids(arrays, cvind_path)
        te = np.flatnonzero(assignments == fold + 1)
        candidate = np.flatnonzero(assignments != fold + 1)
        # Official cvind is PID-disjoint, but verify this again on the runtime cache.
        if set(pids[te]) & set(pids[candidate]):
            raise ValueError('Official folds overlap on exact PID in this cache')
    else:
        outer = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        candidate, te = list(outer.split(np.zeros(len(labels)), labels, groups))[fold]
    tr, va = _inner_validation(labels, pids, candidate, seed+fold, groups)
    _verify(labels, pids, groups, tr, va, te)
    return tr, va, te
