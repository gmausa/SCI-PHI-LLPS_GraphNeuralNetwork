#!/usr/bin/env python
"""
Aggregate saved runs across seeds and compare candidates.

Reads ``results/*.json`` and reports each candidate's per-fold mean per seed,
which candidate leads at each seed, and a paired bootstrap of the reference
(default: the highest mean) against every other candidate, per seed. A
candidate is resolved only when its CI excludes zero at every seed; the rest
are tied. No winner is named.

Usage:
    python scripts/compare_runs.py --model gine
    python scripts/compare_runs.py --model gine --subset scramble --metric auprc
    python scripts/compare_runs.py --model gine --reference gine/onehot
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.config import RESULTS_DIR  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402
from llps.evaluation import metrics as M  # noqa: E402


def candidate_name(record: dict) -> str:
    parts = [record['model']]
    if record.get('features'):
        parts.append(record['features'])
    config = record.get('config') or {}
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
    if (config.get('early_stopping') or 'pooled') != 'pooled':
        parts.append(f"es-{config['early_stopping']}")
    return '/'.join(parts)


def load_records(directory: str, model: str | None, protocol: str | None):
    records = []
    for path in sorted(glob.glob(os.path.join(directory, '*.json'))):
        if os.path.basename(path) == 'holdout_log.jsonl':
            continue
        try:
            with open(path) as fh:
                record = json.load(fh)
        except (json.JSONDecodeError, OSError):
            continue
        if not {'oof_proba', 'per_fold_summary', 'fold_of_row'} <= record.keys():
            continue                        # pre-dates fold-aware comparison
        if (record.get('config') or {}).get('shuffle_labels'):
            continue                        # permutation runs are not candidates
        if model and record['model'] != model:
            continue
        if protocol and record['protocol'] != protocol:
            continue
        record['_path'] = path
        records.append(record)
    return records


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', help='restrict to one model (e.g. gine)')
    p.add_argument('--protocol', default='loso')
    p.add_argument('--subset', default='scramble',
                   choices=['full', 'scramble', 'independent'])
    p.add_argument('--metric', default='auprc_norm',
                   choices=['auprc_norm', 'auprc', 'auroc'],
                   help='default auprc_norm: fold floors differ, so raw '
                        'AUPRC is not comparable across folds')
    p.add_argument('--reference', help='compare against this candidate '
                                       '(default: the highest mean)')
    p.add_argument('--results-dir', default=RESULTS_DIR)
    p.add_argument('--n-boot', type=int, default=2000)
    p.add_argument('--fold-level', action='store_true',
                   help='resample folds (source families) instead of '
                        'peptides within folds')
    args = p.parse_args()

    records = load_records(args.results_dir, args.model, args.protocol)
    if not records:
        print(f'No saved runs in {args.results_dir}; run '
              'scripts/run_experiment.py without --no-save first.')
        return 1

    # every run must have scored the same peptides in the same order
    data = load_dataset(split='dev')
    reference_y = data.y.tolist()
    mismatched = [r['_path'] for r in records if r['y'] != reference_y]
    if mismatched:
        print(f'{len(mismatched)} run(s) ignored: they do not match the '
              f'current development split (e.g. {os.path.basename(mismatched[0])})')
        records = [r for r in records if r['y'] == reference_y]
        if not records:
            return 1

    by_candidate: dict[str, dict[int, dict]] = defaultdict(dict)
    for record in records:
        by_candidate[candidate_name(record)][record['seed']] = record

    seeds = sorted({s for runs in by_candidate.values() for s in runs})
    print(f'{len(records)} run(s), {len(by_candidate)} candidate(s), seeds '
          f'{seeds}; per-fold {args.metric} on {args.subset.upper()}')
    if args.metric == 'auprc':
        print('!! raw AUPRC is not comparable across folds with different '
              'floors; prefer auprc_norm')

    # ---------------------------------------------------------- 1. the table
    def score(record) -> float:
        summary = record['per_fold_summary'].get(args.subset)
        if args.metric == 'auprc' and summary:
            return summary['mean']
        folds = record['per_fold'][args.subset]
        values = [f.get(args.metric, np.nan) for f in folds]
        values = [v for v in values if v is not None and np.isfinite(v)]
        return float(np.mean(values)) if values else float('nan')

    rows = []
    for name, runs in by_candidate.items():
        per_seed = {s: score(r) for s, r in runs.items()}
        values = [v for v in per_seed.values() if np.isfinite(v)]
        rows.append((name, per_seed,
                     float(np.mean(values)) if values else float('nan'),
                     float(np.std(values)) if len(values) > 1 else float('nan')))
    rows.sort(key=lambda r: -(r[2] if np.isfinite(r[2]) else -9))

    header = f'{"candidate":<28}' + ''.join(f'{"seed " + str(s):>10}' for s in seeds)
    header += f'{"mean":>9}{"sd":>7}'
    print('\n=== 1. PER-CANDIDATE SCORES ===')
    print(header)
    print('-' * len(header))
    for name, per_seed, mean, sd in rows:
        line = f'{name:<28}'
        for s in seeds:
            v = per_seed.get(s)
            line += f'{v:>10.3f}' if v is not None and np.isfinite(v) else f'{"--":>10}'
        line += f'{mean:>9.3f}' + (f'{sd:>7.3f}' if np.isfinite(sd) else f'{"--":>7}')
        print(line)

    if len(seeds) < 3:
        print(f'!! only {len(seeds)} seed(s): run at least 3 before concluding')

    # ------------------------------------------------------- 2. is it stable?
    winners = {}
    for s in seeds:
        ranked = [(name, per_seed[s]) for name, per_seed, _, _ in rows
                  if s in per_seed and np.isfinite(per_seed[s])]
        if ranked:
            winners[s] = max(ranked, key=lambda t: t[1])[0]
    distinct = set(winners.values())
    stable = len(distinct) == 1 and len(seeds) >= 2
    print(f'\n=== 2. LEADER PER SEED: {"STABLE" if stable else "UNSTABLE"} ===')
    print('  ' + ', '.join(f'{s}: {winners.get(s, "--")}' for s in seeds))

    # ------------------------------------------------- 3. paired comparisons
    reference = args.reference or rows[0][0]
    if reference not in by_candidate:
        print(f'\n[skip] --reference {reference!r} is not among the '
              f'candidates: {", ".join(by_candidate)}')
        return 0

    mask = data.subset_masks()[args.subset]
    test = (M.paired_fold_bootstrap if args.fold_level
            else M.paired_bootstrap_test)
    level = 'FOLD-LEVEL (families)' if args.fold_level else 'peptides in folds'
    print(f'\n=== 3. PAIRED BOOTSTRAP vs {reference} -- {level} ===')
    print(f'{"candidate":<28}{"seed":>6}{"d" + args.metric:>16}'
          f'{"95% CI":>20}{"p":>8}')
    print('-' * 78)
    verdicts: dict[str, list[bool]] = defaultdict(list)
    for name, _, _, _ in rows:
        if name == reference:
            continue
        for s in seeds:
            this, ref = by_candidate[name].get(s), by_candidate[reference].get(s)
            if this is None or ref is None:
                continue
            result = test(
                np.asarray(ref['y']), np.asarray(this['oof_proba']),
                np.asarray(ref['oof_proba']), mask,
                np.asarray(ref['fold_of_row']),
                n_boot=args.n_boot, seed=s, metric=args.metric)
            lo, hi = result['ci']
            resolved = not (lo <= 0 <= hi)
            verdicts[name].append(resolved)
            print(f'{name:<28}{s:>6}{result["difference"]:>+16.3f}'
                  f'{f"[{lo:+.3f}, {hi:+.3f}]":>20}{result["p_value"]:>8.3f}')

    eliminated, tied = [], []
    for name, flags in verdicts.items():
        (eliminated if flags and all(flags) else tied).append(name)
    print(f'\n=== VERDICT vs {reference} (resolved = CI excludes zero at '
          'every seed) ===')
    print(f'  resolved: {", ".join(sorted(eliminated)) or "(none)"}')
    print(f'  tied    : {", ".join(sorted(tied)) or "(none)"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
