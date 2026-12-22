"""
Cross-validation protocols, shared by every model so all are scored on identical folds.

``loso`` (leave-one-source-out) holds out one positive source family per fold.
Its positive fold assignment is fixed, and ``seed`` only reassigns the
independent negatives, so across-seed spread understates uncertainty: report
the per-fold spread. ``group_kfold`` is repeated grouped, stratified k-fold.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np

from .loading import Dataset

Fold = tuple[np.ndarray, np.ndarray]


def group_kfold(data: Dataset, n_splits: int = 5, seed: int = 0) -> Iterator[Fold]:
    """Grouped, stratified k-fold. Groups never span the train/test boundary."""
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from cv.split(np.zeros((len(data), 1)), data.y, data.groups)


def loso(data: Dataset, seed: int = 0) -> Iterator[Fold]:
    """
    One fold per positive source family: its positives, its scrambles and a
    disjoint share of the independent negatives.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(data))
    families = sorted({g for g, yy in zip(data.groups, data.y) if yy == 1})

    independent = idx[[str(g).startswith('synthetic_neg_') for g in data.groups]]
    shares = np.array_split(rng.permutation(independent), len(families))

    for family, share in zip(families, shares):
        test = np.concatenate([idx[data.groups == family], share])
        yield np.setdiff1d(idx, test), test


def get_protocol(name: str):
    """Look up a protocol by name (``'loso'`` or ``'group_kfold'``)."""
    try:
        return {'loso': loso, 'group_kfold': group_kfold}[name]
    except KeyError:
        raise ValueError(f'unknown CV protocol {name!r}; '
                         f'expected one of loso, group_kfold') from None


def make_folds(data: Dataset, protocol: str = 'loso', seed: int = 0,
               **kwargs) -> list[Fold]:
    """Materialise folds and assert no group spans the train/test boundary."""
    folds = list(get_protocol(protocol)(data, seed=seed, **kwargs))
    for train_idx, test_idx in folds:
        overlap = set(data.groups[train_idx]) & set(data.groups[test_idx])
        assert not overlap, f'group(s) leaked across split: {sorted(overlap)[:3]}'
        assert len(set(train_idx) & set(test_idx)) == 0, 'row leaked across split'
    covered = np.concatenate([te for _, te in folds])
    assert len(np.unique(covered)) == len(data), 'not every row is tested exactly once'
    return folds


def block_permute_labels(data: Dataset, folds, seed: int = 0,
                         subset: str = 'scramble') -> np.ndarray:
    """
    Permute labels within (fold x subset) blocks, for the negative control.

    Unlike a global shuffle, this keeps each fold's prevalence, floor and
    scorability, so the null is scored against the same chance level as the
    observed run. Only ``subset`` is preserved exactly: ``scramble`` and
    ``independent`` share the positives, so both cannot be held at once. No
    label permutation detects leakage that never touches the labels.
    """
    y = data.y.copy()
    rng = np.random.default_rng(seed)

    fold_of = np.full(len(data), -1, dtype=int)
    for i, (_, test_idx) in enumerate(folds):
        fold_of[test_idx] = i

    in_subset = data.subset_masks()[subset]
    for i in range(len(folds)):
        for member in (True, False):
            block = np.where((fold_of == i) & (in_subset == member))[0]
            if len(block) > 1:
                y[block] = rng.permutation(y[block])
    return y


def inner_validation_split(data: Dataset, train_idx: np.ndarray,
                           frac: float = 0.2, seed: int = 0) -> Fold:
    """Grouped validation set carved from a training fold, for early stopping."""
    rng = np.random.default_rng(seed)
    groups = np.array([str(g) for g in data.groups[train_idx]])
    # hold out whole families; singleton negatives fill the balance
    families = sorted({g for g, yy in zip(groups, data.y[train_idx]) if yy == 1})
    n_hold = max(1, int(round(frac * len(families))))
    held = set(rng.permutation(families)[:n_hold])

    mask = np.array([g in held for g in groups])
    # only singleton negatives: a scramble moved alone would split its group
    singles = np.where(~mask & np.array([g.startswith('synthetic_neg_')
                                         for g in groups]))[0]
    n_extra = int(round(frac * len(singles)))
    mask[rng.permutation(singles)[:n_extra]] = True

    if mask.all() or not mask.any():          # degenerate fold: skip early stopping
        return train_idx, np.array([], dtype=int)
    return train_idx[~mask], train_idx[mask]
