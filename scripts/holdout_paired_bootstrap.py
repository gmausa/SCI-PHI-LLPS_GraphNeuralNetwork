#!/usr/bin/env python
"""
POST HOC paired bootstrap on the held-out split, from saved predictions only.

rf/dpc against rgcn/onehot and gine/onehot on the 35 ``scramble``-subset
peptides, scored as one set: 2000 resamples, both models on the same resample,
single-class resamples dropped. Seed 0 from ``holdout_log.jsonl``, seeds 1-4
from ``results/holdout_posthoc_seed_sensitivity/``. Nothing is refitted. Post
hoc at every seed: not declared before the split was opened.

Usage:
    python scripts/holdout_paired_bootstrap.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.config import RESULTS_DIR  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402

LOG_PATH = os.path.join(RESULTS_DIR, 'holdout_log.jsonl')
POSTHOC_DIR = os.path.join(RESULTS_DIR, 'holdout_posthoc_seed_sensitivity')
OUT_PATH = os.path.join(RESULTS_DIR, 'holdout_paired_bootstrap.json')
REFERENCE = 'rf'
GRAPH_MODELS = ('rgcn', 'gine')
LABELS = {'rf': 'rf/dpc', 'rgcn': 'rgcn/onehot', 'gine': 'gine/onehot'}
SEEDS = (0, 1, 2, 3, 4)
N_BOOT = 2000


def _records(seed: int) -> dict[str, dict]:
    if seed == 0:
        with open(LOG_PATH) as fh:
            log = [json.loads(line) for line in fh if line.strip()]
        return {r['model']: r for r in log if r['seed'] == 0}
    out = {}
    for model in (REFERENCE, *GRAPH_MODELS):
        with open(os.path.join(POSTHOC_DIR, f'{model}_seed{seed}.json')) as fh:
            out[model] = json.load(fh)
    return out


def _scores(y, p) -> tuple[float, float]:
    """(AUPRC, AUPRC_norm) over one set; floor is that set's prevalence."""
    auprc = average_precision_score(y, p)
    floor = y.mean()
    return auprc, (auprc - floor) / (1 - floor)


def main() -> int:
    test = load_dataset(split='test')
    mask = test.subset_masks()['scramble']
    y = test.y[mask]
    assert len(y) == 35 and y.sum() == 13, (len(y), y.sum())

    results = {}
    print('POST HOC paired bootstrap, held-out scramble subset '
          f'(n={len(y)}, {int(y.sum())} positives), {N_BOOT} resamples. '
          'd = rf/dpc minus graph model; * = 95% interval excludes zero.')
    print(f'{"seed":<22}{"comparison":<26}{"d AUPRC_norm":>14}'
          f'{"95% PI":>18}{"d AUPRC":>10}{"95% PI":>18}')
    print('-' * 108)
    for seed in SEEDS:
        recs = _records(seed)
        proba = {}
        for model, r in recs.items():
            assert r['y'] == test.y.tolist(), f'{model} seed {seed}: labels differ'
            proba[model] = np.asarray(r['proba'])[mask]

        # one set of resamples per seed, shared by both comparisons
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
        idx = idx[[0 < y[i].sum() < len(i) for i in idx]]

        for model in GRAPH_MODELS:
            obs_ref, obs_g = _scores(y, proba[REFERENCE]), _scores(y, proba[model])
            diffs = np.array([np.subtract(_scores(y[i], proba[REFERENCE][i]),
                                          _scores(y[i], proba[model][i]))
                              for i in idx])       # columns: AUPRC, norm
            out = {}
            for j, metric in ((1, 'auprc_norm'), (0, 'auprc')):
                lo, hi = np.percentile(diffs[:, j], [2.5, 97.5])
                out[metric] = {
                    'observed': float(obs_ref[j] - obs_g[j]),
                    'bootstrap_mean': float(diffs[:, j].mean()),
                    'pi95': [float(lo), float(hi)],
                    'excludes_zero': bool(lo > 0 or hi < 0),
                }
            out['n_boot'] = int(len(idx))
            results[f'seed{seed}/{REFERENCE}-{model}'] = out
            n, a = out['auprc_norm'], out['auprc']
            status = 'pre-registered' if seed == 0 else 'post-hoc refit'
            label = f'{seed} ({status})'
            pair = f'{LABELS[REFERENCE]} - {LABELS[model]}'
            n_pi = '[{:+.3f}, {:+.3f}]'.format(*n['pi95'])
            a_pi = '[{:+.3f}, {:+.3f}]'.format(*a['pi95'])
            print(f'{label:<22}{pair:<26}{n["bootstrap_mean"]:>+14.3f}'
                  f'{n_pi:>18}{a["bootstrap_mean"]:>+10.3f}{a_pi:>18}'
                  + ('  *' if n['excludes_zero'] else '')
                  + ('  (raw *)' if a['excludes_zero'] else ''))

    with open(OUT_PATH, 'w') as fh:
        json.dump({'analysis': 'posthoc_holdout_paired_bootstrap',
                   'preregistered': False, 'subset': 'scramble',
                   'n_boot_requested': N_BOOT, 'results': results}, fh, indent=1)
    print(f'\nwritten to {OUT_PATH}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
