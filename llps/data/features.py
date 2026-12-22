"""
Classical (non-graph) sequence features.

Extractors follow a ``fit(train_sequences)`` / ``transform(any)`` contract, and
the runner calls ``fit`` on training folds only. Anything that depends on the
corpus rather than on one sequence (such as a vocabulary) must be learned in
``fit``. Register new extractors with ``@register('name')``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from ..config import AA_ALPHABET, LOCALCIDER_UNDEFINED

#: Kyte-Doolittle hydropathy.
KD_HYDROPATHY = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5,
    'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9,
    'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9,
    'Y': -1.3, 'V': 4.2,
}

REGISTRY: dict[str, Callable[..., 'FeatureExtractor']] = {}


def register(name: str):
    def decorator(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return decorator


def get_extractor(name: str, **kwargs) -> 'FeatureExtractor':
    if name not in REGISTRY:
        raise ValueError(f'unknown feature set {name!r}; '
                         f'available: {sorted(REGISTRY)}')
    return REGISTRY[name](**kwargs)


class FeatureExtractor(ABC):
    """Base class. ``fit`` sees training sequences only."""
    name: str = 'unnamed'

    def fit(self, sequences: list[str]) -> 'FeatureExtractor':
        """Learn any corpus-dependent state. Default: nothing to learn."""
        return self

    @abstractmethod
    def transform(self, sequences: list[str]) -> np.ndarray: ...

    @property
    @abstractmethod
    def feature_names(self) -> list[str]: ...

    def fit_transform(self, sequences: list[str]) -> np.ndarray:
        return self.fit(sequences).transform(sequences)


@register('aac')
class AminoAcidComposition(FeatureExtractor):
    """20-dim residue frequency. Per-sequence, so nothing to fit."""

    def transform(self, sequences):
        return np.array([[s.count(a) / len(s) for a in AA_ALPHABET]
                         for s in sequences])

    @property
    def feature_names(self):
        return [f'aac_{a}' for a in AA_ALPHABET]


@register('dpc')
class DipeptideComposition(FeatureExtractor):
    """
    Dipeptide frequency over the dipeptides found in at least
    ``min_sequences`` training sequences. The vocabulary is learned in ``fit``.
    """

    def __init__(self, min_sequences: int = 5):
        self.min_sequences = min_sequences
        self.vocabulary_: list[str] = []
        self._index: dict[str, int] = {}

    def fit(self, sequences):
        occurrences: dict[str, int] = {}
        for s in sequences:
            for d in {s[i:i + 2] for i in range(len(s) - 1)}:
                occurrences[d] = occurrences.get(d, 0) + 1
        self.vocabulary_ = sorted(d for d, n in occurrences.items()
                                  if n >= self.min_sequences)
        self._index = {d: i for i, d in enumerate(self.vocabulary_)}
        return self

    def transform(self, sequences):
        X = np.zeros((len(sequences), len(self.vocabulary_)))
        for r, s in enumerate(sequences):
            denom = max(len(s) - 1, 1)
            for i in range(len(s) - 1):
                j = self._index.get(s[i:i + 2])
                if j is not None:
                    X[r, j] += 1 / denom
        return X

    @property
    def feature_names(self):
        return [f'dpc_{d}' for d in self.vocabulary_]


@register('patterning')
class PatterningDescriptors(FeatureExtractor):
    """
    localCIDER patterning descriptors (kappa, Omega) plus basic physicochemistry.

    localCIDER returns ``-1.0`` when kappa or Omega is undefined (no charged
    residues), and that sentinel is class-correlated here. By default each
    becomes a value column (NaN where undefined, imputed in the model pipeline)
    plus a ``*_defined`` indicator. ``raw_sentinel=True`` passes ``-1.0`` through.
    """

    #: Per-sequence cache. Safe across folds: a pure function of one sequence.
    _cache: dict[tuple[str, bool], list[float]] = {}

    def __init__(self, raw_sentinel: bool = False):
        self.raw_sentinel = raw_sentinel

    def _descriptors(self, seq: str) -> list[float]:
        key = (seq, self.raw_sentinel)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        from localcider.sequenceParameters import SequenceParameters
        sp = SequenceParameters(seq)
        kappa, omega = sp.get_kappa(), sp.get_Omega()
        base = [sp.get_FCR(), sp.get_NCPR(),
                float(np.mean([KD_HYDROPATHY[c] for c in seq])), float(len(seq))]
        if self.raw_sentinel:
            row = [kappa, omega] + base
        else:
            k_def = not np.isclose(kappa, LOCALCIDER_UNDEFINED)
            o_def = not np.isclose(omega, LOCALCIDER_UNDEFINED)
            row = [kappa if k_def else np.nan, omega if o_def else np.nan,
                   float(k_def), float(o_def)] + base
        self._cache[key] = row
        return row

    def transform(self, sequences):
        return np.asarray([self._descriptors(s) for s in sequences], dtype=float)

    @property
    def feature_names(self):
        head = (['kappa', 'omega'] if self.raw_sentinel
                else ['kappa', 'omega', 'kappa_defined', 'omega_defined'])
        return head + ['FCR', 'NCPR', 'hydropathy', 'length']


@register('patpairs')
class PatterningPairs(FeatureExtractor):
    """
    Counts of the residue pairs a patterning edge joins in the peptide graph:
    two residues of the same class (R/K, D/E or F/W/Y/H) at most ``window``
    apart, unordered, divided by ``len - 1``. The class rule comes from
    :mod:`llps.data.graphs`, and the 16-pair vocabulary is fixed in advance.
    """

    def __init__(self, window: int = 3):
        from .graphs import _UNCLASSED, _residue_class
        self.window = window
        cls = {a: _residue_class(a) for a in AA_ALPHABET}
        classed = [a for a in AA_ALPHABET if cls[a] != _UNCLASSED]
        self.vocabulary_ = sorted({''.join(sorted(a + b))
                                   for a in classed for b in classed
                                   if cls[a] == cls[b]})
        self._index = {p: i for i, p in enumerate(self.vocabulary_)}

    def transform(self, sequences):
        X = np.zeros((len(sequences), len(self.vocabulary_)))
        for r, s in enumerate(sequences):
            denom = max(len(s) - 1, 1)
            for i in range(len(s)):
                for j in range(i + 1, min(i + 1 + self.window, len(s))):
                    # only same-class pairs are in the vocabulary
                    k = self._index.get(''.join(sorted(s[i] + s[j])))
                    if k is not None:
                        X[r, k] += 1 / denom
        return X

    @property
    def feature_names(self):
        return [f'pat_{p}' for p in self.vocabulary_]


@register('dpc-patpairs')
class DipeptidePatterningPairs(FeatureExtractor):
    """``dpc`` plus ``patpairs``: the backbone and patterning edges as counts."""

    def __init__(self):
        self.parts = [DipeptideComposition(), PatterningPairs()]

    def fit(self, sequences):
        for p in self.parts:
            p.fit(sequences)
        return self

    def transform(self, sequences):
        return np.hstack([p.transform(sequences) for p in self.parts])

    @property
    def feature_names(self):
        return [n for p in self.parts for n in p.feature_names]


@register('wl')
class WeisfeilerLehmanFeatures(FeatureExtractor):
    """
    Weisfeiler-Lehman subtree features of the peptide graph (Shervashidze et
    al., JMLR 2011).

    Each iteration relabels a residue by its label plus the sorted
    ``(edge type, neighbour label)`` pairs over the graph models' edges (type
    ``b``, ``p`` or ``bp``). Labels stay as strings, so they never collide.
    Features are label counts at iterations 0..``iterations`` divided by
    length; iteration 0 is composition. As in ``dpc``, the vocabulary is
    learned in ``fit``.
    """

    #: Per-sequence cache. Safe across folds: a pure function of one sequence.
    _cache: dict[tuple[str, int, int], dict[str, int]] = {}

    def __init__(self, iterations: int = 2, min_sequences: int = 5,
                 window: int = 3):
        self.iterations = iterations
        self.min_sequences = min_sequences
        self.window = window
        self.vocabulary_: list[str] = []
        self._index: dict[str, int] = {}

    def _counts(self, seq: str) -> dict[str, int]:
        key = (seq, self.iterations, self.window)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        from .graphs import _UNCLASSED, _residue_class
        n = len(seq)
        nbrs: list[dict[int, str]] = [{} for _ in range(n)]
        for i in range(n - 1):                        # backbone first
            nbrs[i][i + 1] = nbrs[i + 1][i] = 'b'
        cls = [_residue_class(c) for c in seq]
        for i in range(n):                            # then patterning
            for j in range(i + 1, min(i + 1 + self.window, n)):
                if cls[i] == cls[j] and cls[i] != _UNCLASSED:
                    for a, b in ((i, j), (j, i)):
                        nbrs[a][b] = nbrs[a].get(b, '') + 'p'
        level = list(seq)
        counts: dict[str, int] = {}
        for h in range(self.iterations + 1):
            if h:
                level = [level[v] + '(' + ','.join(sorted(
                    f'{t}:{level[u]}' for u, t in nbrs[v].items())) + ')'
                    for v in range(n)]
            for lab in level:
                counts[f'{h}:{lab}'] = counts.get(f'{h}:{lab}', 0) + 1
        self._cache[key] = counts
        return counts

    def fit(self, sequences):
        occurrences: dict[str, int] = {}
        for s in sequences:
            for lab in self._counts(s):
                occurrences[lab] = occurrences.get(lab, 0) + 1
        self.vocabulary_ = sorted(lab for lab, k in occurrences.items()
                                  if k >= self.min_sequences)
        self._index = {lab: i for i, lab in enumerate(self.vocabulary_)}
        return self

    def transform(self, sequences):
        X = np.zeros((len(sequences), len(self.vocabulary_)))
        for r, s in enumerate(sequences):
            for lab, k in self._counts(s).items():
                j = self._index.get(lab)
                if j is not None:
                    X[r, j] = k / len(s)
        return X

    @property
    def feature_names(self):
        return [f'wl{lab}' for lab in self.vocabulary_]


@register('all')
class CombinedFeatures(FeatureExtractor):
    """Concatenation of aac + dpc + patterning. Fits each part on training data."""

    def __init__(self, **kwargs):
        self.parts = [AminoAcidComposition(), DipeptideComposition(),
                      PatterningDescriptors(**kwargs)]

    def fit(self, sequences):
        for p in self.parts:
            p.fit(sequences)
        return self

    def transform(self, sequences):
        return np.hstack([p.transform(sequences) for p in self.parts])

    @property
    def feature_names(self):
        return [n for p in self.parts for n in p.feature_names]
