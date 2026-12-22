"""
Does a model use sequence order, or only composition?

A scramble is a permutation of its source positive, so a model reading only
composition must score the two identically.

``pair_divergence``
    |p(positive) - p(scramble)| over composition-identical pairs, from saved
    out-of-fold predictions. A scramble shares its source's CV group, so both
    are scored by a fold model that saw neither.
``occlusion_profile`` / ``composition_dependence``
    Per-residue effects, and how far a residue's identity alone explains them
    across a pair.
"""
from __future__ import annotations

import collections

import numpy as np

from ..data.loading import _composition


def composition_pairs(data) -> list[tuple[int, int]]:
    """``(positive_index, scramble_index)`` for every positive and each of its scrambles."""
    by_composition: dict[tuple, list[int]] = collections.defaultdict(list)
    for i, seq in enumerate(data.sequences):
        by_composition[_composition(seq)].append(i)

    pairs = []
    for members in by_composition.values():
        positives = [i for i in members if data.y[i] == 1]
        scrambles = [i for i in members
                     if data.y[i] == 0 and data.is_scramble[i]]
        for p in positives:
            for s in scrambles:
                pairs.append((p, s))
    return pairs


def pair_divergence(proba, pairs, tol: float = 1e-6) -> dict:
    """
    How far apart a model puts composition-identical peptides. ``identical``
    counts pairs closer than ``tol``, which sits above float32 summation noise
    (~1e-7 for an order-blind network).
    """
    proba = np.asarray(proba, dtype=float)
    if not pairs:
        return {k: float('nan') for k in
                ('n_pairs', 'median', 'mean', 'identical', 'frac_identical')}

    deltas = np.array([abs(proba[p] - proba[s]) for p, s in pairs])
    ok = deltas[np.isfinite(deltas)]
    identical = int((ok < tol).sum())
    return {'n_pairs': int(len(ok)),
            'median': float(np.median(ok)),
            'mean': float(ok.mean()),
            'identical': identical,
            'frac_identical': float(identical / len(ok))}


def _baseline_row(graphs) -> np.ndarray:
    """Mean node-feature vector over the corpus -- the 'average residue'."""
    stacked = np.concatenate([g.x.detach().cpu().numpy() for g in graphs])
    return stacked.mean(axis=0)


def occlusion_profile(estimator, graphs, index: int,
                      baseline: np.ndarray | None = None) -> np.ndarray:
    """
    p(intact) - p(residue i replaced by the average residue), per residue.
    Substitution keeps length and edges fixed. Needs only ``predict_proba``.
    """
    graph = graphs[index]
    n = int(graph.x.shape[0])
    if baseline is None:
        baseline = _baseline_row(graphs)

    intact = float(estimator.predict_proba([graph])[0])
    variants = []
    for i in range(n):
        masked = graph.clone()
        masked.x = masked.x.clone()
        masked.x[i] = masked.x.new_tensor(baseline)
        variants.append(masked)
    if not variants:
        return np.zeros(0)
    occluded = np.asarray(estimator.predict_proba(variants), dtype=float)
    return intact - occluded


def residue_type_profile(sequence: str, attribution) -> dict[str, float]:
    """Mean attribution per residue type, discarding position."""
    attribution = np.asarray(attribution, dtype=float)
    sums: dict[str, list[float]] = collections.defaultdict(list)
    for residue, value in zip(sequence, attribution):
        sums[residue].append(float(value))
    return {residue: float(np.mean(values)) for residue, values in sums.items()}


def composition_dependence(seq_a: str, attr_a, seq_b: str, attr_b) -> float:
    """
    Correlation of per-residue-type attributions across a peptide and its
    scramble: ~1 when identity alone decides them. NaN with fewer than three
    shared residue types.
    """
    pa = residue_type_profile(seq_a, attr_a)
    pb = residue_type_profile(seq_b, attr_b)
    shared = sorted(set(pa) & set(pb))
    if len(shared) < 3:
        return float('nan')
    va = np.array([pa[r] for r in shared])
    vb = np.array([pb[r] for r in shared])
    if np.std(va) < 1e-12 or np.std(vb) < 1e-12:
        return float('nan')
    return float(np.corrcoef(va, vb)[0, 1])
