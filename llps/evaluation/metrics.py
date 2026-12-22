"""
Metrics.

* Scores are reported per subset (``full``, ``scramble``, ``independent``),
  never as one number: the independent negatives are separable by composition,
  the scrambles only by order.
* ``auprc_norm = (AUPRC - floor) / (1 - floor)``: 0 at the prevalence floor,
  1 at perfect. Floors differ by subset and by fold, so raw AUPRC is not
  comparable across them and every comparison defaults to ``auprc_norm``.
* Under leave-one-source-out each fold has its own model on its own
  probability scale, so comparisons are made per fold and averaged. Pooled
  scores are reference only.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe(fn, y, p) -> float:
    """Metrics are undefined for single-class inputs; return NaN rather than raising."""
    y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y) or len(y) < 2:
        return float('nan')
    return float(fn(y, p))


def score(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """AUPRC, AUROC, normalised AUPRC and the prevalence floor for one population."""
    floor = float(np.mean(y)) if len(y) else float('nan')
    auprc = _safe(average_precision_score, y, proba)
    norm = ((auprc - floor) / (1 - floor)
            if np.isfinite(auprc) and 0 < floor < 1 else float('nan'))
    return {'auprc': auprc, 'auprc_norm': norm,
            'auroc': _safe(roc_auc_score, y, proba),
            'floor': floor, 'n': int(len(y)), 'n_pos': int(np.sum(y))}


def pooled_metrics(y, proba, masks: dict[str, np.ndarray]) -> dict[str, dict]:
    """Score pooled out-of-fold predictions over each subset."""
    return {tag: score(y[m], proba[m]) for tag, m in masks.items()}


def per_fold_metrics(y, proba, folds, masks: dict[str, np.ndarray]
                     ) -> dict[str, list[dict]]:
    """Score each fold independently."""
    out: dict[str, list[dict]] = {tag: [] for tag in masks}
    for _, test_idx in folds:
        for tag, mask in masks.items():
            sel = test_idx[mask[test_idx]]
            out[tag].append(score(y[sel], proba[sel]) if len(sel)
                            else {'auprc': float('nan'), 'n': 0})
    return out


def summarise_per_fold(per_fold: dict[str, list[dict]],
                       metric: str = 'auprc') -> dict[str, dict]:
    """Mean / sd / median / min / max across folds, ignoring undefined folds."""
    summary = {}
    for tag, folds in per_fold.items():
        vals = np.array([f.get(metric, np.nan) for f in folds], dtype=float)
        ok = vals[np.isfinite(vals)]
        summary[tag] = {
            'mean': float(ok.mean()) if len(ok) else float('nan'),
            'sd': float(ok.std(ddof=1)) if len(ok) > 1 else float('nan'),
            'median': float(np.median(ok)) if len(ok) else float('nan'),
            'min': float(ok.min()) if len(ok) else float('nan'),
            'max': float(ok.max()) if len(ok) else float('nan'),
            'n_folds_scored': int(len(ok)), 'n_folds': int(len(vals)),
        }
    return summary


def bootstrap_ci(y, proba, mask, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0, metric: str = 'auprc') -> tuple[float, float]:
    """
    Percentile bootstrap CI over pooled predictions. Valid only when one model
    made every prediction, as in the held-out evaluation. Out-of-fold
    predictions come from one model per fold.
    """
    rng = np.random.default_rng(seed)
    yy, pp = y[mask], proba[mask]
    fn = average_precision_score if metric == 'auprc' else roc_auc_score
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yy), len(yy))
        v = _safe(fn, yy[idx], pp[idx])
        if np.isfinite(v):
            stats.append(v)
    if not stats:
        return float('nan'), float('nan')
    return (float(np.percentile(stats, 100 * alpha / 2)),
            float(np.percentile(stats, 100 * (1 - alpha / 2))))


def _metric_value(y, proba, metric: str) -> float:
    """One metric on one fold. ``auprc_norm`` rescales by that fold's floor."""
    if metric == 'auroc':
        return _safe(roc_auc_score, y, proba)
    auprc = _safe(average_precision_score, y, proba)
    if metric == 'auprc':
        return auprc
    floor = float(np.mean(y))
    return ((auprc - floor) / (1 - floor)
            if np.isfinite(auprc) and 0 < floor < 1 else float('nan'))


def _fold_values(y, proba, folds, metric: str) -> dict[int, float]:
    """Metric per fold, keyed by fold id; unscorable folds are omitted."""
    out = {}
    for f in np.unique(folds):
        if f < 0:
            continue                        # row never appeared in a test fold
        sel = folds == f
        v = _metric_value(y[sel], proba[sel], metric)
        if np.isfinite(v):
            out[int(f)] = v
    return out


def fold_mean(y, proba, folds, mask=None, metric: str = 'auprc_norm') -> float:
    """A metric averaged over folds. Single-class folds are dropped."""
    y, proba, folds = np.asarray(y), np.asarray(proba), np.asarray(folds)
    if mask is not None:
        y, proba, folds = y[mask], proba[mask], folds[mask]
    values = _fold_values(y, proba, folds, metric)
    return float(np.mean(list(values.values()))) if values else float('nan')


def chance_level(y, folds, mask=None, metric: str = 'auprc_norm',
                 n_draws: int = 2000, seed: int = 0) -> dict:
    """
    The statistic under random predictions on these folds: mean, sd and upper
    percentiles of the null. Not zero: average precision is biased upward at
    small n, and the floor correction does not remove that.
    """
    y = np.asarray(y)
    folds = np.asarray(folds)
    rng = np.random.default_rng(seed)
    values = np.array([fold_mean(y, rng.random(len(y)), folds, mask, metric)
                       for _ in range(n_draws)])
    ok = values[np.isfinite(values)]
    if not len(ok):
        return {k: float('nan') for k in ('mean', 'sd', 'p95', 'p99', 'n')}
    return {'mean': float(ok.mean()), 'sd': float(ok.std(ddof=1)),
            'p95': float(np.percentile(ok, 95)),
            'p99': float(np.percentile(ok, 99)), 'n': int(len(ok))}


def _percentile_ci(values, observed, metric: str, n_units: int) -> dict:
    """Shared return shape for both bootstrap levels."""
    if not len(values):
        return {'difference': observed, 'ci': (float('nan'),) * 2,
                'p_value': float('nan'), 'n_boot': 0, 'metric': metric,
                'n_units': n_units}
    values = np.asarray(values)
    p = 2 * min((values <= 0).mean(), (values >= 0).mean())
    return {'difference': float(observed),
            'ci': (float(np.percentile(values, 2.5)),
                   float(np.percentile(values, 97.5))),
            'p_value': float(min(p, 1.0)),
            'n_boot': int(len(values)), 'metric': metric, 'n_units': n_units}


def paired_fold_bootstrap(y, proba_a, proba_b, mask, folds, n_boot: int = 2000,
                          seed: int = 0, metric: str = 'auprc_norm') -> dict:
    """
    Paired bootstrap resampling folds (source families) rather than peptides.

    Matches a claim about unseen families. It ignores within-fold noise, so it
    is usually wider than :func:`paired_bootstrap_test` but can be tighter for
    a small difference that is consistent across folds. With few folds the
    interval is coarse. Only folds scorable for both models are used.
    """
    y = np.asarray(y)[mask]
    pa, pb = np.asarray(proba_a)[mask], np.asarray(proba_b)[mask]
    folds = np.asarray(folds)[mask]

    va = _fold_values(y, pa, folds, metric)
    vb = _fold_values(y, pb, folds, metric)
    shared = sorted(va.keys() & vb.keys())
    if not shared:
        return _percentile_ci([], float('nan'), metric, 0)

    da = np.array([va[f] for f in shared])
    db = np.array([vb[f] for f in shared])
    observed = float(da.mean() - db.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(shared), size=(n_boot, len(shared)))
    diffs = da[idx].mean(axis=1) - db[idx].mean(axis=1)
    return _percentile_ci(diffs[np.isfinite(diffs)], observed, metric,
                          len(shared))


def fold_interval(y, proba, folds, mask=None, n_boot: int = 2000,
                  seed: int = 0, metric: str = 'auprc_norm') -> dict:
    """
    Family-level CI for one model's per-fold mean, in the shape of
    :func:`paired_fold_bootstrap` (``difference`` holds the estimate).
    """
    y, proba, folds = np.asarray(y), np.asarray(proba), np.asarray(folds)
    if mask is not None:
        y, proba, folds = y[mask], proba[mask], folds[mask]

    values = _fold_values(y, proba, folds, metric)
    if not values:
        return _percentile_ci([], float('nan'), metric, 0)

    d = np.array(list(values.values()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    out = _percentile_ci(means[np.isfinite(means)], float(d.mean()), metric,
                         len(d))
    # a one-model interval has no null at zero; p is meaningless here
    out['p_value'] = float('nan')
    return out


def paired_bootstrap_test(y, proba_a, proba_b, mask, folds, n_boot: int = 2000,
                          seed: int = 0, metric: str = 'auprc_norm') -> dict:
    """
    Paired bootstrap of the per-fold mean, resampling peptides within folds.

    Never pools predictions across folds. Both models are scored on the same
    resample, and a fold counts only when scorable for both.
    """
    y = np.asarray(y)[mask]
    pa, pb = np.asarray(proba_a)[mask], np.asarray(proba_b)[mask]
    folds = np.asarray(folds)[mask]

    def difference(yy, ppa, ppb, ff) -> float:
        va, vb = (_fold_values(yy, ppa, ff, metric),
                  _fold_values(yy, ppb, ff, metric))
        shared = va.keys() & vb.keys()
        if not shared:
            return float('nan')
        return (float(np.mean([va[k] for k in shared]))
                - float(np.mean([vb[k] for k in shared])))

    observed = difference(y, pa, pb, folds)

    rng = np.random.default_rng(seed)
    groups = [np.where(folds == f)[0] for f in np.unique(folds)]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g), replace=True)
                              for g in groups])
        d = difference(y[idx], pa[idx], pb[idx], folds[idx])
        if np.isfinite(d):
            diffs.append(d)
    if not diffs:
        return {'difference': observed, 'ci': (float('nan'),) * 2,
                'p_value': float('nan'), 'n_boot': 0, 'metric': metric}
    diffs = np.asarray(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {'difference': float(observed),
            'ci': (float(np.percentile(diffs, 2.5)),
                   float(np.percentile(diffs, 97.5))),
            'p_value': float(min(p, 1.0)),
            'n_boot': int(len(diffs)), 'metric': metric}
