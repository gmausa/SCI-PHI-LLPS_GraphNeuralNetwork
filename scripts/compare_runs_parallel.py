#!/usr/bin/env python
"""
``compare_runs.py`` with the paired bootstraps spread over worker processes.

Each test is seeded by its run's seed, so the numbers are identical to the
sequential script whatever the scheduling. Same elimination rule: a candidate
is resolved only when its CI excludes zero at every seed. Development split
only.

Usage:
    python scripts/compare_runs_parallel.py --reference rf/dpc
    python scripts/compare_runs_parallel.py --model gine --subset independent
    python scripts/compare_runs_parallel.py --workers 4 --n-boot 2000
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# parallel across tests, so keep each worker's BLAS single-threaded
os.environ.setdefault('OMP_NUM_THREADS', '1')

from llps.config import RESULTS_DIR                       # noqa: E402
from llps.data.loading import load_dataset                # noqa: E402
from compare_runs import candidate_name, load_records     # noqa: E402

_G: dict = {}


def _init(subset: str) -> None:
    """Per-worker setup: the mask and the metrics module, loaded once."""
    from llps.evaluation import metrics as M
    _G['mask'] = load_dataset(split='dev').subset_masks()[subset]
    _G['M'] = M


def _run_test(task):
    name, seed, y, proba, ref_proba, folds, n_boot, metric, fold_level = task
    test = (_G['M'].paired_fold_bootstrap if fold_level
            else _G['M'].paired_bootstrap_test)
    r = test(np.asarray(y), np.asarray(proba), np.asarray(ref_proba),
             _G['mask'], np.asarray(folds),
             n_boot=n_boot, seed=seed, metric=metric)
    lo, hi = r['ci']
    return name, seed, float(r['difference']), float(lo), float(hi), float(r['p_value'])


def score(record: dict, subset: str, metric: str) -> float:
    """Per-fold mean of ``metric``, skipping folds the metric is undefined on."""
    summary = record['per_fold_summary'].get(subset)
    if metric == 'auprc' and summary:
        return summary['mean']
    values = [f.get(metric, np.nan) for f in record['per_fold'][subset]]
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else float('nan')


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', help='restrict to one model (e.g. gine)')
    p.add_argument('--protocol', default='loso')
    p.add_argument('--subset', default='scramble',
                   choices=['full', 'scramble', 'independent'])
    p.add_argument('--metric', default='auprc_norm',
                   choices=['auprc_norm', 'auprc', 'auroc'])
    p.add_argument('--reference', help='compare against this candidate '
                                       '(default: the highest mean)')
    p.add_argument('--results-dir', default=RESULTS_DIR)
    p.add_argument('--n-boot', type=int, default=2000)
    p.add_argument('--fold-level', action='store_true',
                   help='resample FOLDS (source families) instead of peptides')
    p.add_argument('--workers', type=int, default=6,
                   help='worker processes (default 6)')
    args = p.parse_args()

    records = load_records(args.results_dir, args.model, args.protocol)
    if not records:
        print(f'No saved runs found in {args.results_dir}.')
        return 1

    data = load_dataset(split='dev')
    reference_y = data.y.tolist()
    mismatched = [r for r in records if r['y'] != reference_y]
    if mismatched:
        print(f'{len(mismatched)} run(s) ignored: they do not match the '
              'current development split')
        records = [r for r in records if r['y'] == reference_y]
        if not records:
            return 1

    by_candidate: dict[str, dict[int, dict]] = defaultdict(dict)
    for record in records:
        by_candidate[candidate_name(record)][record['seed']] = record
    seeds = sorted({s for runs in by_candidate.values() for s in runs})

    rows = []
    for name, runs in by_candidate.items():
        per_seed = {s: score(r, args.subset, args.metric) for s, r in runs.items()}
        values = [v for v in per_seed.values() if np.isfinite(v)]
        rows.append((name, per_seed,
                     float(np.mean(values)) if values else float('nan')))
    rows.sort(key=lambda r: -(r[2] if np.isfinite(r[2]) else -9))

    print(f'{len(records)} run(s), {len(by_candidate)} candidate(s), seeds '
          f'{seeds}; per-fold {args.metric} on {args.subset.upper()}')
    print('\n=== 1. PER-CANDIDATE SCORES ===')
    header = f'{"candidate":<30}' + ''.join(f'{"seed " + str(s):>10}' for s in seeds) + f'{"mean":>9}'
    print(header)
    print('-' * len(header))
    for name, per_seed, mean in rows:
        line = f'{name:<30}'
        for s in seeds:
            v = per_seed.get(s)
            line += f'{v:>10.3f}' if v is not None and np.isfinite(v) else f'{"--":>10}'
        print(line + f'{mean:>9.3f}')

    reference = args.reference or rows[0][0]
    if reference not in by_candidate:
        print(f'\n[skip] --reference {reference!r} not among the candidates.')
        return 0

    tasks = []
    for name, _, _ in rows:
        if name == reference:
            continue
        for s in seeds:
            this, ref = by_candidate[name].get(s), by_candidate[reference].get(s)
            if this is None or ref is None:
                continue
            tasks.append((name, s, ref['y'], this['oof_proba'], ref['oof_proba'],
                          ref['fold_of_row'], args.n_boot, args.metric,
                          args.fold_level))

    level = 'FOLD-LEVEL (families)' if args.fold_level else 'peptides in folds'
    print(f'\n=== 2. PAIRED BOOTSTRAP vs {reference} -- {level} === '
          f'{len(tasks)} tests, {args.n_boot} resamples, {args.workers} workers')

    results = []
    with Pool(args.workers, initializer=_init, initargs=(args.subset,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_run_test, tasks, chunksize=1), 1):
            results.append(r)
            if i % 100 == 0:
                print(f'  {i}/{len(tasks)} tests done', flush=True)

    per_candidate: dict[str, list] = defaultdict(list)
    for name, seed, d, lo, hi, pv in results:
        per_candidate[name].append((seed, d, lo, hi, pv))

    print(f'\n{"candidate":<30}{"mean d":>10}{"CI excl. 0":>13}{"verdict":>26}')
    print('-' * 79)
    eliminated, tied = [], []
    ordered = [n for n, _, _ in rows if n in per_candidate]
    for name in ordered:
        entries = sorted(per_candidate[name])
        diffs = [e[1] for e in entries]
        resolved = [not (e[2] <= 0 <= e[3]) for e in entries]
        all_resolved = len(entries) == len(seeds) and all(resolved)
        directions = {np.sign(d) for d in diffs}
        if all_resolved and len(directions) == 1:
            verdict = 'RESOLVED ' + ('BEATS ref' if diffs[0] > 0 else 'LOSES to ref')
            eliminated.append(name)
        elif all_resolved:
            verdict = 'RESOLVED (direction flips)'
            eliminated.append(name)
        else:
            verdict = 'tied'
            tied.append(name)
        print(f'{name:<30}{np.mean(diffs):>+10.3f}'
              f'{f"{sum(resolved)}/{len(entries)}":>13}{verdict:>26}')

    print(f'\n=== VERDICT vs {reference} (resolved = CI excludes zero at '
          'every seed) ===')
    print(f'  resolved: {", ".join(sorted(eliminated)) or "(none)"}')
    print(f'  tied    : {len(tied)} candidate(s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
