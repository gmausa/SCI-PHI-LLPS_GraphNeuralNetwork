"""Dataset loading: one path for every model, so all see identical rows, labels, groups and subsets."""
from __future__ import annotations

import collections
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import XLSX_PATH
from .provenance import canonical_source


def _composition(seq: str) -> tuple:
    """Residue multiset: equal iff one sequence is a permutation of the other."""
    return tuple(sorted(collections.Counter(seq).items()))


@dataclass(frozen=True)
class Dataset:
    """
    The dataset plus everything the evaluation protocol needs.

    ``groups`` is the CV grouping key (rules in :func:`load_dataset`).
    ``is_scramble`` marks negatives that are a permutation of some positive:
    only sequence order can separate them from it. ``split`` is ``'dev'``,
    ``'test'`` or ``'all'``.
    """
    frame: pd.DataFrame
    sequences: list[str]
    y: np.ndarray
    groups: np.ndarray
    is_scramble: np.ndarray
    split: str = 'all'

    def __len__(self) -> int:
        return len(self.sequences)

    def subset(self, mask: np.ndarray, split: str = 'all') -> 'Dataset':
        """Restrict to rows where ``mask`` is True, preserving all derived columns."""
        mask = np.asarray(mask, dtype=bool)
        frame = self.frame.loc[mask].reset_index(drop=True)
        return Dataset(
            frame=frame,
            sequences=[s for s, keep in zip(self.sequences, mask) if keep],
            y=self.y[mask],
            groups=self.groups[mask],
            is_scramble=self.is_scramble[mask],
            split=split,
        )

    @property
    def n_families(self) -> int:
        """Number of distinct positive source families."""
        return len({g for g, yy in zip(self.groups, self.y) if yy == 1})

    def subset_masks(self) -> dict[str, np.ndarray]:
        """
        The populations metrics are reported over: ``full``, ``scramble``
        (positives vs their scrambles, where only order separates them) and
        ``independent`` (positives vs independent negatives, separable by
        composition alone).
        """
        return {
            'full': np.ones(len(self), bool),
            'scramble': (self.y == 1) | self.is_scramble,
            'independent': (self.y == 1) | ((self.y == 0) & ~self.is_scramble),
        }

    def describe(self) -> str:
        n_ind = int(((self.y == 0) & ~self.is_scramble).sum())
        return (f'{self.split} split: {len(self)} peptides, '
                f'{int(self.y.sum())} positive, {int((1 - self.y).sum())} '
                f'negative ({int(self.is_scramble.sum())} scrambles, '
                f'{n_ind} independent), {self.n_families} source families')


def load_dataset(xlsx_path: str | None = None,
                 group_scrambles_with_source: bool = True,
                 split: str = 'dev') -> Dataset:
    """
    Load the dataset and derive labels, CV groups and subset masks.

    ``split='dev'`` (default) returns the development peptides, where all model
    selection happens. ``'test'`` returns the held-out peptides, for
    ``scripts/evaluate_holdout.py`` only. ``'all'`` is for data auditing. With
    no holdout generated yet, ``'dev'`` warns and returns everything.

    Grouping: positives by canonical source (:mod:`llps.data.provenance`);
    each scramble with the family whose positive it permutes, so it never sits
    in training while its source is tested; independent negatives in singleton
    groups.
    """
    df = pd.read_excel(xlsx_path or XLSX_PATH, sheet_name='Sheet1')
    df['y'] = (df['LLPS (Y/N)'] == 'Y').astype(int)
    df['source'] = [canonical_source(a) for a in df['Article link']]

    # composition -> source families of positives having that composition
    pos_by_comp: dict[tuple, set] = {}
    for r in df[df.y == 1].itertuples():
        pos_by_comp.setdefault(_composition(r.Sequence), set()).add(r.source)

    is_scramble, groups = [], []
    for i, r in enumerate(df.itertuples()):
        if r.y == 1:
            is_scramble.append(False)
            groups.append(r.source)
            continue
        srcs = pos_by_comp.get(_composition(r.Sequence))
        scramble = bool(srcs)
        is_scramble.append(scramble)
        if scramble and len(srcs) == 1 and group_scrambles_with_source:
            groups.append(next(iter(srcs)))
        else:
            groups.append(f'synthetic_neg_{i}')

    df['is_scramble'] = is_scramble
    df['group'] = groups

    full = Dataset(
        frame=df,
        sequences=df['Sequence'].astype(str).tolist(),
        y=df.y.values.astype(int),
        groups=df.group.values.astype(object),
        is_scramble=np.asarray(is_scramble, dtype=bool),
        split='all',
    )
    if split == 'all':
        return full
    if split not in ('dev', 'test'):
        raise ValueError(f"split must be 'dev', 'test' or 'all', got {split!r}")

    from . import holdout as holdout_module
    if not holdout_module.exists():
        if split == 'test':
            raise FileNotFoundError(
                'no held-out test set exists yet. Generate it once with:\n'
                '    python scripts/make_holdout.py')
        warnings.warn(
            'No held-out test set found, so split="dev" is returning ALL 259 '
            'peptides. Any score computed now is a development estimate over '
            'the whole dataset with no clean test set behind it. Generate one '
            'with: python scripts/make_holdout.py',
            RuntimeWarning, stacklevel=2)
        return full

    hold = holdout_module.load()
    holdout_module.verify(hold, full.sequences, full.y)
    is_test = hold.mask(full.sequences)
    keep = is_test if split == 'test' else ~is_test
    return full.subset(keep, split=split)
