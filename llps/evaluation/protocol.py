"""
The evaluation protocol: one code path scores every model on identical folds.

Feature extractors are fit on training folds only, early stopping uses a
grouped split carved from the training fold, and :func:`make_folds` asserts
that no group spans train and test.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..config import environment_manifest
from ..data.features import get_extractor
from ..data.loading import Dataset
from ..data.splits import (block_permute_labels, inner_validation_split,
                           make_folds)
from ..models.base import get_model
from ..progress import advance, task
from . import metrics as M


@dataclass
class ExperimentResult:
    """One run, with everything needed to re-analyse it without rerunning."""
    model: str
    features: str | None
    protocol: str
    seed: int
    oof_proba: np.ndarray
    y: np.ndarray
    fold_of_row: np.ndarray
    pooled: dict
    per_fold: dict
    per_fold_summary: dict
    config: dict = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    #: Per fold, graph models only: early-stopping rule applied, kept epoch.
    fold_info: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'model': self.model, 'features': self.features,
            'protocol': self.protocol, 'seed': self.seed,
            'pooled': self.pooled, 'per_fold': self.per_fold,
            'per_fold_summary': self.per_fold_summary,
            'config': self.config, 'manifest': self.manifest,
            'runtime_s': self.runtime_s, 'fold_info': self.fold_info,
            'oof_proba': self.oof_proba.tolist(), 'y': self.y.tolist(),
            'fold_of_row': self.fold_of_row.tolist(),
        }


def _slice(representation, idx):
    """Index either a dense matrix or a list of graphs."""
    if isinstance(representation, np.ndarray):
        return representation[idx]
    return [representation[i] for i in idx]


def _attach_dense_features(graphs, matrix):
    """Copy per-graph dense features onto graph objects for the hybrid model."""
    import copy

    import torch
    out = []
    for g, row in zip(graphs, matrix):
        g = copy.copy(g)
        g.dense_features = torch.tensor(row, dtype=torch.float).view(1, -1)
        out.append(g)
    return out


def scramble_validation_mask(data: Dataset, inner_val: np.ndarray,
                             y: np.ndarray) -> np.ndarray | None:
    """
    Inner-validation rows for the ``'scramble'`` early-stopping rule: every
    scramble, plus the positives of held families that have one. None when
    that leaves a single class (the caller falls back to pooled).
    """
    groups = [str(g) for g in data.groups[inner_val]]
    scramble = np.asarray(data.is_scramble[inner_val], bool)
    with_scrambles = {g for g, s in zip(groups, scramble) if s}
    keep = scramble | np.array([data.y[i] == 1 and g in with_scrambles
                                for i, g in zip(inner_val, groups)])
    if len(set(y[inner_val][keep])) < 2:
        return None
    return keep


def run_experiment(data: Dataset, model: str, features: str | None = 'aac',
                   protocol: str = 'loso', seed: int = 0,
                   node_features: str = 'descriptors',
                   global_node: bool = False,
                   positional: bool = False,
                   polar_class: bool = False,
                   edge_mode: str = 'real',
                   rewire_seed: int | None = None,
                   model_params: dict | None = None,
                   feature_params: dict | None = None,
                   shuffle_labels: bool = False,
                   shuffle_within: str = 'scramble',
                   early_stopping: str = 'pooled',
                   verbose: bool = False) -> ExperimentResult:
    """
    Cross-validate one model and return per-fold and pooled results.

    ``node_features``, ``global_node``, ``positional``, ``polar_class``,
    ``edge_mode`` and ``rewire_seed`` configure graph models (see
    :mod:`llps.data.graphs`) and are recorded in the config. ``early_stopping``
    is ``'pooled'`` (whole inner validation set) or ``'scramble'`` (see
    :func:`scramble_validation_mask`); the rule and kept epoch per fold go to
    ``fold_info``. ``shuffle_labels`` permutes labels within (fold x subset)
    blocks, for the negative control.
    """
    if early_stopping not in ('pooled', 'scramble'):
        raise ValueError(f'unknown early_stopping {early_stopping!r}; '
                         "expected 'pooled' or 'scramble'")
    started = time.perf_counter()
    model_params = dict(model_params or {})
    feature_params = dict(feature_params or {})

    # folds are built before any label permutation, so the control keeps them
    folds = make_folds(data, protocol=protocol, seed=seed)

    y = data.y.copy()
    if shuffle_labels:
        y = block_permute_labels(data, folds, seed=seed,
                                 subset=shuffle_within)
    probe = get_model(model, seed=seed, **model_params)
    representation = probe.representation
    uses_graphs = representation in ('graphs', 'hybrid')
    uses_features = representation in ('features', 'hybrid')

    graphs = None
    if uses_graphs:
        from ..data.graphs import build_graphs
        graphs = build_graphs(data, node_features=node_features,
                              global_node=global_node,
                              polar_class=polar_class,
                              edge_mode=edge_mode,
                              **({} if rewire_seed is None
                                 else {'rewire_seed': rewire_seed}))
        model_params.setdefault('positional', positional)

    oof = np.full(len(data), np.nan)
    fold_of_row = np.full(len(data), -1, dtype=int)
    fold_info = []

    label = f'{model} {features or node_features}'
    with task(label, total=len(folds)) as progress:
        for fold_i, (train_idx, test_idx) in enumerate(folds):
            fold_of_row[test_idx] = fold_i
            params = dict(model_params)
            train_seqs = [data.sequences[i] for i in train_idx]

            fold_graphs = graphs
            if uses_features:
                extractor = get_extractor(features, **feature_params)
                extractor.fit(train_seqs)
                params.setdefault('feature_names', extractor.feature_names)

            if representation == 'hybrid':
                dense = extractor.transform(data.sequences)
                fold_graphs = _attach_dense_features(graphs, dense)

            if uses_graphs:
                fit_kwargs = {}
                inner_train, inner_val = inner_validation_split(
                    data, train_idx, seed=seed + fold_i)
                rule, n_scored = 'none', 0
                if len(inner_val):
                    X_train = _slice(fold_graphs, inner_train)
                    fit_kwargs['val_data'] = (_slice(fold_graphs, inner_val),
                                              y[inner_val])
                    y_train = y[inner_train]
                    rule, n_scored = 'pooled', len(inner_val)
                    if early_stopping == 'scramble':
                        keep = scramble_validation_mask(data, inner_val, y)
                        if keep is None:
                            rule = 'pooled_fallback'
                        else:
                            fit_kwargs['val_mask'] = keep
                            rule, n_scored = 'scramble', int(keep.sum())
                else:
                    X_train, y_train = _slice(fold_graphs, train_idx), y[train_idx]
                X_test = _slice(fold_graphs, test_idx)
                est = get_model(model, seed=seed + fold_i, **params)
                est.fit(X_train, y_train, **fit_kwargs)
                fold_info.append({
                    'early_stopping': rule, 'n_val': int(len(inner_val)),
                    'n_val_scored': n_scored,
                    'best_epoch': getattr(est, 'best_epoch_', None),
                    'epochs_run': getattr(est, 'epochs_run_', None)})
            else:
                X_train = extractor.transform(train_seqs)
                X_test = extractor.transform(
                    [data.sequences[i] for i in test_idx])
                est = get_model(model, seed=seed + fold_i, **params)
                est.fit(X_train, y[train_idx])

            oof[test_idx] = est.predict_proba(X_test)
            advance(progress, suffix=f'n={len(test_idx)}')
            if verbose:
                print(f'    fold {fold_i:2d}  train={len(train_idx):3d} '
                      f'test={len(test_idx):3d}')

    assert not np.isnan(oof).any(), 'some rows never received a prediction'

    # a model that only borrows the graph training loop records no graph options
    graph_inputs = uses_graphs and probe.uses_graph_inputs
    masks = data.subset_masks()
    pooled = M.pooled_metrics(y, oof, masks)
    per_fold = M.per_fold_metrics(y, oof, folds, masks)

    return ExperimentResult(
        model=model, features=features if uses_features else None,
        protocol=protocol, seed=seed, oof_proba=oof, y=y,
        fold_of_row=fold_of_row, pooled=pooled, per_fold=per_fold,
        per_fold_summary=M.summarise_per_fold(per_fold),
        config={'model_params': model_params, 'feature_params': feature_params,
                'node_features': node_features if graph_inputs else None,
                'global_node': global_node if graph_inputs else None,
                'positional': positional if graph_inputs else None,
                'polar_class': polar_class if graph_inputs else None,
                'edge_mode': edge_mode if graph_inputs else None,
                'early_stopping': early_stopping if graph_inputs else None,
                'rewire_seed': (rewire_seed if graph_inputs
                                and edge_mode.startswith('random') else None),
                'representation': representation,
                'shuffle_labels': shuffle_labels,
                'shuffle_within': shuffle_within if shuffle_labels else None,
                'n_folds': len(folds),
                'tunes_hyperparameters': probe.tunes_hyperparameters},
        manifest=environment_manifest(),
        runtime_s=time.perf_counter() - started,
        fold_info=fold_info,
    )


def permutation_test(data: Dataset, model: str, features: str | None = 'aac',
                     protocol: str = 'loso', n_permutations: int = 20,
                     seed: int = 0, node_features: str = 'descriptors',
                     **kwargs) -> dict:
    """
    Negative control: re-run the whole pipeline on shuffled labels.

    Scored like everything else, as the per-fold mean of ``auprc_norm``, and
    compared with the measured chance level. Labels are shuffled
    within (fold x subset) blocks, which preserves the ``shuffle_within``
    subset exactly; the other subsets are marked ``structure_preserved:
    False``. Pooled values are kept under ``pooled_*`` for reference.
    """
    def per_fold_norm(result) -> dict:
        summary = M.summarise_per_fold(result.per_fold, 'auprc_norm')
        return {tag: summary[tag]['mean'] for tag in summary}

    preserved = kwargs.pop('shuffle_within', 'scramble')
    observed = run_experiment(data, model, features, protocol, seed=seed,
                              node_features=node_features, **kwargs)
    observed_norm = per_fold_norm(observed)
    masks = data.subset_masks()

    null, null_pooled = [], []
    with task(f'permutations ({model})', total=n_permutations) as progress:
        for i in range(n_permutations):
            r = run_experiment(data, model, features, protocol,
                               seed=seed + 1 + i, node_features=node_features,
                               shuffle_labels=True, shuffle_within=preserved,
                               **kwargs)
            scores = per_fold_norm(r)
            null.append(scores)
            null_pooled.append({tag: r.pooled[tag]['auprc'] for tag in r.pooled})
            advance(progress, suffix=f"null={scores['scramble']:+.3f}")

    out = {}
    for tag in observed.per_fold_summary:
        obs = observed_norm[tag]
        vals = np.array([n[tag] for n in null], dtype=float)
        pooled_vals = np.array([n[tag] for n in null_pooled], dtype=float)
        finite = vals[np.isfinite(vals)]
        chance = M.chance_level(observed.y, observed.fold_of_row,
                                masks.get(tag), 'auprc_norm', seed=seed)
        out[tag] = {
            'metric': 'auprc_norm (per-fold mean)',
            'structure_preserved': (tag == preserved),
            'observed': obs,
            'chance': chance['mean'],
            'chance_sd': chance['sd'],
            'chance_p95': chance['p95'],
            'null_mean': float(np.nanmean(vals)),
            'null_sd': (float(np.nanstd(vals, ddof=1))
                        if len(finite) > 1 else float('nan')),
            'null_max': float(np.nanmax(vals)),
            'p_value': float((np.sum(finite >= obs) + 1) / (len(finite) + 1)),
            'n_permutations': int(len(finite)),
            'pooled_observed': observed.pooled[tag]['auprc'],
            'pooled_floor': observed.pooled[tag]['floor'],
            'pooled_null_mean': float(np.nanmean(pooled_vals)),
        }
    out['_config'] = {
        'preserved_subset': preserved,
        'model': model, 'features': features, 'node_features': node_features,
        'protocol': protocol, 'seed': seed,
        'n_permutations': int(n_permutations),
        'observed_config': observed.config,
    }
    return out
