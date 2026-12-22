#!/usr/bin/env python
"""
Development comparisons for the design controls of ``holdout_fairness.py``.

Paired bootstrap on the development ``scramble`` subset at peptide and family
level, 2000 resamples, seeds 0-4, ``auprc_norm``, as for every other
development comparison. Fits nothing. Writes
``results/fairness_controls_dev_bootstrap.json``.

Usage:
    python scripts/fairness_dev_bootstrap.py [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compare_runs import candidate_name, load_records  # noqa: E402
from llps.config import RESULTS_DIR  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402
from llps.evaluation import metrics as M  # noqa: E402

OUT_PATH = os.path.join(RESULTS_DIR, 'fairness_controls_dev_bootstrap.json')
SEEDS = (0, 1, 2, 3, 4)
N_BOOT = 2000
#: (candidate, reference); difference is candidate minus reference.
PAIRS = [
    ('mlp/dpc', 'rf/dpc'),
    ('rf/wl', 'rf/dpc'),
    ('extratrees/wl', 'extratrees/dpc'),
    ('rf/wl', 'gine/onehot'),
    ('rf/wl', 'rgcn/onehot'),
    ('mlp/dpc', 'gine/onehot'),
    ('hybrid-small/dpc/onehot', 'gine/onehot'),
    ('hybrid-small/dpc/onehot', 'rf/dpc'),
    ('mlp/dpc', 'logreg/dpc'),
]
LEVELS = {'peptide': 'paired_bootstrap_test', 'family': 'paired_fold_bootstrap'}


def _job(task):
    level, cand, ref, seed, y, pa, pb, mask, folds = task
    res = getattr(M, LEVELS[level])(y, pa, pb, mask, folds, n_boot=N_BOOT,
                                    seed=seed, metric='auprc_norm')
    lo, hi = (float(v) for v in res['ci'])
    return level, cand, ref, seed, {'difference': float(res['difference']),
                                    'ci95': [lo, hi],
                                    'excludes_zero': not (lo <= 0 <= hi)}


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()

    data = load_dataset(split='dev')
    ref_y = data.y.tolist()
    by = defaultdict(dict)
    for r in load_records(RESULTS_DIR, None, 'loso'):
        if r['y'] == ref_y:
            by[candidate_name(r)][r['seed']] = r
    mask = data.subset_masks()['scramble']

    tasks = []
    for level in LEVELS:
        for cand, ref in PAIRS:
            for seed in SEEDS:
                rc, rr = by[cand].get(seed), by[ref].get(seed)
                if rc is None or rr is None:
                    print(f'missing run: {cand} or {ref} at seed {seed}')
                    return 1
                if rc['fold_of_row'] != rr['fold_of_row']:
                    print(f'folds differ: {cand} vs {ref} at seed {seed}')
                    return 1
                tasks.append((level, cand, ref, seed, np.asarray(rr['y']),
                              np.asarray(rc['oof_proba']), np.asarray(rr['oof_proba']),
                              mask, np.asarray(rr['fold_of_row'])))
    print(f'{len(tasks)} paired bootstraps on {args.workers} workers...', flush=True)

    results = defaultdict(lambda: defaultdict(dict))
    with Pool(args.workers) as pool:
        for i, (level, cand, ref, seed, res) in enumerate(
                pool.imap_unordered(_job, tasks, chunksize=1), 1):
            results[level][f'{cand} - {ref}'][seed] = res
            if i % 50 == 0:
                print(f'  {i}/{len(tasks)}', flush=True)

    out = {'analysis': 'fairness_controls_dev_bootstrap',
           'declared': '2026-12-03', 'preregistered': False,
           'subset': 'scramble', 'metric': 'auprc_norm', 'n_boot': N_BOOT,
           'difference': 'candidate - reference', 'levels': {}}
    print('* = 95% CI excludes zero')
    for level in LEVELS:
        print(f'\n--- {level} level ---')
        out['levels'][level] = {}
        for cand, ref in PAIRS:
            key = f'{cand} - {ref}'
            rows = [dict(seed=s, **results[level][key][s]) for s in SEEDS]
            out['levels'][level][key] = rows
            k = sum(r['excludes_zero'] for r in rows)
            mean = np.mean([r['difference'] for r in rows])
            cis = ' '.join('[{:+.2f},{:+.2f}]{}'.format(*r['ci95'],
                           '*' if r['excludes_zero'] else '') for r in rows)
            print(f'{cand:<24} - {ref:<16} mean d {mean:+.3f}  resolved {k}/5  {cis}')
    with open(OUT_PATH, 'w') as fh:
        json.dump(out, fh, indent=1)
    print(f'\nwritten to {OUT_PATH}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
