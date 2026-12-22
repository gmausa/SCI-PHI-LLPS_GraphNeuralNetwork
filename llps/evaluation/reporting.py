"""
Reporting: tables for the console, JSON for everything else.

Each run is saved with its out-of-fold predictions, per-fold and pooled
metrics, configuration, seed and package versions.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np

from ..config import RESULTS_DIR

SUBSETS = ('full', 'scramble', 'independent')
#: Column order of the console summary: the order-only task first.
SUMMARY_SUBSETS = ('scramble', 'independent', 'full')


def result_slug(result) -> str:
    """A run's identity in its filename: model, inputs, graph options, protocol, seed."""
    config = result.config or {}
    parts = [result.model]
    if result.features:
        parts.append(result.features)
    node_features = config.get('node_features')
    if node_features:
        parts.append(node_features)
    if (config.get('edge_mode') or 'real') != 'real':
        parts.append(f"edges-{config['edge_mode']}")
        if config.get('rewire_seed') is not None:
            parts.append(f"rw{config['rewire_seed']}")
    if config.get('polar_class'):
        parts.append('polar')
    if config.get('global_node'):
        parts.append('global')
    if config.get('positional'):
        parts.append('pos')
    parts += [result.protocol, f'seed{result.seed}']
    return '_'.join(parts)


def save_result(result, directory: str | None = None) -> str:
    """Write one ExperimentResult to timestamped JSON. Returns the path."""
    directory = directory or RESULTS_DIR
    os.makedirs(directory, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path = os.path.join(directory, f'{stamp}_{result_slug(result)}.json')
    with open(path, 'w') as fh:
        json.dump(result.to_dict(), fh, indent=2)
    return path


def _fmt(value: float, width: int = 6) -> str:
    return ' ' * (width - 3) + ' nan' if not np.isfinite(value) else f'{value:.3f}'


def summarise(result, metric: str = 'auprc', subset: str = 'scramble') -> dict:
    """Per-fold summary for one run and metric (recomputes if not cached)."""
    from .metrics import summarise_per_fold
    if metric == 'auprc' and subset in result.per_fold_summary:
        return result.per_fold_summary[subset]
    return summarise_per_fold(result.per_fold, metric)[subset]


def summary_table(results: dict, metric: str = 'auprc_norm') -> str:
    """
    Per-fold mean (sd) of ``metric`` on each subset, one row per run, sorted by
    the scramble mean. ``results`` maps a label (or a tuple of label parts) to
    an ExperimentResult.
    """
    rows = []
    for label, r in results.items():
        name = ('/'.join(map(str, label)) if isinstance(label, tuple)
                else str(label))
        s = {sub: summarise(r, metric, sub) for sub in SUMMARY_SUBSETS}
        rows.append((s['scramble']['mean'], name, s))
    rows.sort(key=lambda t: -(t[0] if np.isfinite(t[0]) else -9))

    width = max([len('run')] + [len(name) for _, name, _ in rows]) + 2
    head = (f"{'run':<{width}}"
            + ''.join(f'{sub:>16}' for sub in SUMMARY_SUBSETS)
            + f"{'folds':>8}")
    lines = [f'Per-fold {metric}, mean (sd) over folds. '
             '0 = prevalence floor, 1 = perfect.', head, '-' * len(head)]
    for _, name, s in rows:
        cells = ''.join(f"{s[sub]['mean']:.3f} ({s[sub]['sd']:.3f})".rjust(16)
                        for sub in SUMMARY_SUBSETS)
        scr = s['scramble']
        folds = f"{scr['n_folds_scored']}/{scr['n_folds']}"
        lines.append(f'{name:<{width}}{cells}{folds:>8}')
    return '\n'.join(lines)


def per_fold_table(result, subset: str = 'scramble') -> str:
    """Per-fold breakdown for one run: which families it fails on."""
    folds = result.per_fold[subset]
    lines = [f'=== PER-FOLD ({subset}) : {result.model}'
             f'/{result.features or "graphs"} ===',
             f"{'fold':>4} {'n':>5} {'n_pos':>6} {'AUPRC':>8} {'floor':>7} {'AUROC':>8}"]
    lines.append('-' * 42)
    for i, f in enumerate(folds):
        if not f.get('n'):
            lines.append(f'{i:>4} {"--- empty ---":>28}')
            continue
        lines.append(f"{i:>4} {f['n']:>5} {f.get('n_pos', 0):>6} "
                     f"{_fmt(f.get('auprc', float('nan'))):>8} "
                     f"{f.get('floor', float('nan')):>7.3f} "
                     f"{_fmt(f.get('auroc', float('nan'))):>8}")
    s = result.per_fold_summary[subset]
    lines.append('-' * 42)
    lines.append(f"mean {s['mean']:.3f} | sd {s['sd']:.3f} | median "
                 f"{s['median']:.3f} | min {s['min']:.3f} | max {s['max']:.3f}"
                 f"  ({s['n_folds_scored']}/{s['n_folds']} folds scorable)")
    return '\n'.join(lines)


NULL_NOTE = """\
Only the row without "(not preserved)" is a valid control. Its null should sit
at the measured CHANCE. The smallest attainable p is 1/(n+1)."""


def permutation_table(perm: dict) -> str:
    """Label-permutation negative control, scored per-fold on auprc_norm."""
    lines = ['=== LABEL-PERMUTATION NEGATIVE CONTROL ===',
             f"{'subset':<14} {'observed':>9} {'chance':>7} {'null mean':>10} "
             f"{'null sd':>8} {'null max':>9} {'p':>7}",
             '-' * 68]
    for tag in SUBSETS:
        if tag not in perm:
            continue
        d = perm[tag]
        preserved = d.get('structure_preserved', True)
        row = (f"{tag:<14} {d['observed']:>9.3f} {d['chance']:>7.3f} "
               f"{d['null_mean']:>10.3f} {d['null_sd']:>8.3f} "
               f"{d['null_max']:>9.3f} {d['p_value']:>7.3f}")
        lines.append(row if preserved else row + '   (not preserved)')
    lines.append(NULL_NOTE)
    return '\n'.join(lines)


def save_permutation(perm: dict, directory: str | None = None) -> str:
    """
    Write a permutation control to JSON. Returns the path. Named
    ``*_permutation.json`` so ``scripts/compare_runs.py`` skips it.
    """
    directory = directory or RESULTS_DIR
    os.makedirs(directory, exist_ok=True)
    cfg = perm.get('_config', {})
    parts = [str(cfg.get('model', 'unknown'))]
    if cfg.get('features'):
        parts.append(str(cfg['features']))
    observed = cfg.get('observed_config') or {}
    if observed.get('node_features'):
        parts.append(str(observed['node_features']))
    parts += [str(cfg.get('protocol', 'loso')), f"seed{cfg.get('seed', 0)}",
              'permutation']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path = os.path.join(directory, f"{stamp}_{'_'.join(parts)}.json")
    with open(path, 'w') as fh:
        json.dump(perm, fh, indent=2)
    return path


def comparison_table(comparisons: list[dict], reference: str = '') -> str:
    """Paired bootstrap comparisons between models, on the per-fold mean."""
    metric = comparisons[0].get('metric', 'auprc_norm') if comparisons else ''
    title = 'PAIRED COMPARISONS' + (f' vs {reference}' if reference else '')
    lines = [f'=== {title} (per-fold mean, resampled within folds) ===',
             f"{'comparison':<34} {'subset':<13} {'d' + metric:>11} "
             f"{'95% CI':>18} {'p':>7}",
             '-' * 87]
    for c in comparisons:
        lo, hi = c['ci']
        lines.append(f"{c['label']:<34} {c['subset']:<13} "
                     f"{c['difference']:>+11.3f} "
                     f"{f'[{lo:+.3f}, {hi:+.3f}]':>18} {c['p_value']:>7.3f}")
    lines.append('d > 0: the listed run scored higher. A CI spanning zero is '
                 'unresolved.')
    return '\n'.join(lines)
