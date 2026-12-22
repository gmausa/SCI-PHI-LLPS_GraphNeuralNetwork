#!/usr/bin/env python
"""
Development-only check: early stopping on the scramble subset vs pooled.

Graph models keep the epoch with the best average precision on the inner
validation set. This compares that pooled rule with scoring only positives
against their own scrambles (:func:`scramble_validation_mask`), for
rgcn/onehot and gine/onehot, LOSO, seeds 0-4. When no held family has
scrambles, a fold falls back to the pooled rule; when only some do, the other
families' positives drop out. The summary counts both.

Runs are written atomically, one file each, and re-running skips recorded runs.
The held-out split is never loaded.

Usage:
    python scripts/early_stopping_scramble.py             # run / resume
    python scripts/early_stopping_scramble.py --summary   # tables, fits nothing
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.config import RESULTS_DIR  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402
from llps.data.splits import inner_validation_split, make_folds  # noqa: E402
from llps.evaluation import metrics as M  # noqa: E402
from llps.evaluation.protocol import (run_experiment,  # noqa: E402
                                      scramble_validation_mask)

OUT_DIR = os.path.join(RESULTS_DIR, 'early_stopping_scramble')
MODELS = ('rgcn', 'gine')
NODE_FEATURES = 'onehot'
SEEDS = (0, 1, 2, 3, 4)
RULES = ('pooled', 'scramble')
SUBSETS = ('scramble', 'independent')
N_BOOT = 2000


def _run_path(model: str, seed: int, rule: str) -> str:
    return os.path.join(OUT_DIR,
                        f'{model}_{NODE_FEATURES}_loso_seed{seed}_es-{rule}.json')


def _load(path: str) -> dict | None:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _atomic_write(path: str, record: dict) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(record, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dfd = os.open(os.path.dirname(path), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def run() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_dataset(split='dev')
    todo = [(seed, model, rule) for seed in SEEDS for model in MODELS
            for rule in RULES if _load(_run_path(model, seed, rule)) is None]
    print(f'{len(SEEDS) * len(MODELS) * len(RULES) - len(todo)} run(s) '
          f'recorded, {len(todo)} to go', flush=True)
    for seed, model, rule in todo:
        r = run_experiment(data, model, features=None, protocol='loso',
                           seed=seed, node_features=NODE_FEATURES,
                           early_stopping=rule)
        _atomic_write(_run_path(model, seed, rule), r.to_dict())
        used = [f['early_stopping'] for f in r.fold_info]
        print(f'{model}/{NODE_FEATURES} seed {seed} es-{rule}: '
              f'{r.runtime_s:.0f}s, folds '
              f'{ {u: used.count(u) for u in sorted(set(used))} }', flush=True)
    print('all runs recorded; tables with --summary')
    return 0


# ------------------------------------------------------------------ summary
def _bootstrap(task):
    level, subset, model, seed, y, pa, pb, mask, folds = task
    test = (M.paired_fold_bootstrap if level == 'family'
            else M.paired_bootstrap_test)
    r = test(y, pa, pb, mask, folds, n_boot=N_BOOT, seed=seed,
             metric='auprc_norm')
    return (level, subset, model, seed), r


def _validation_composition(data, seed: int) -> list[dict]:
    """Per fold: rows the scramble rule scores, and positives it leaves out."""
    out = []
    for fold_i, (train_idx, _) in enumerate(make_folds(data, 'loso', seed=seed)):
        _, inner_val = inner_validation_split(data, train_idx, seed=seed + fold_i)
        keep = scramble_validation_mask(data, inner_val, data.y)
        n_pos = int(data.y[inner_val].sum())
        if keep is None:
            out.append({'case': 'fallback', 'n_scored': len(inner_val),
                        'pos_dropped': 0})
            continue
        dropped = n_pos - int(data.y[inner_val][keep].sum())
        out.append({'case': 'mixed' if dropped else 'all',
                    'n_scored': int(keep.sum()), 'pos_dropped': dropped})
    return out


def _latest_saved(model: str, seed: int) -> dict | None:
    """Most recent default-config run of the same candidate in results/."""
    for path in sorted(glob.glob(os.path.join(
            RESULTS_DIR, f'*_{model}_{NODE_FEATURES}_loso_seed{seed}.json')),
            reverse=True):
        r = _load(path)
        c = (r or {}).get('config') or {}
        if (r and not c.get('shuffle_labels') and c.get('edge_mode') == 'real'
                and not any(c.get(k) for k in ('global_node', 'positional',
                                               'polar_class'))):
            return r
    return None


def summary() -> int:
    runs = {(m, s, rule): _load(_run_path(m, s, rule))
            for m in MODELS for s in SEEDS for rule in RULES}
    missing = [k for k, v in runs.items() if v is None]
    if missing:
        print(f'{len(missing)} run(s) missing, e.g. {missing[0]}. Run first.')
        return 1

    data = load_dataset(split='dev')
    masks = data.subset_masks()
    y = data.y
    for (m, s, rule), r in runs.items():
        assert r['y'] == y.tolist(), f'{m} seed {s} {rule}: dev split changed'
        assert r['config']['early_stopping'] == rule
    for m in MODELS:
        for s in SEEDS:
            assert (runs[(m, s, 'pooled')]['fold_of_row']
                    == runs[(m, s, 'scramble')]['fold_of_row']), 'unpaired folds'

    print('Early stopping, scramble-only vs pooled: development split, LOSO, '
          f'{NODE_FEATURES} nodes, seeds {SEEDS[0]}-{SEEDS[-1]}\n')

    # ------------------------------------------------ 1. fallback per seed
    print('=== 1. INNER VALIDATION SETS UNDER THE SCRAMBLE RULE (10 folds; '
          'fallback = pooled AP) ===')
    print(f'{"seed":>4}  {"fallback to pooled":>18}  {"mixed (pos dropped)":>20}'
          f'  {"all held families scrambled":>27}')
    composition = {}
    for s in SEEDS:
        comp = _validation_composition(data, s)
        composition[s] = comp
        for m in MODELS:                          # recorded == recomputed
            info = runs[(m, s, 'scramble')]['fold_info']
            for c, f in zip(comp, info):
                assert f['n_val_scored'] == c['n_scored']
                assert (f['early_stopping'] == 'pooled_fallback') == (
                    c['case'] == 'fallback')
        n = {k: sum(c['case'] == k for c in comp)
             for k in ('fallback', 'mixed', 'all')}
        mixed = f'{n["mixed"]} ({sum(c["pos_dropped"] for c in comp)})'
        print(f'{s:>4}  {n["fallback"]:>18}  {mixed:>20}  {n["all"]:>27}')

    # ------------------------------------------- 2. per-fold-mean scores
    def fm(r, subset):
        return M.fold_mean(y, np.asarray(r['oof_proba']),
                           np.asarray(r['fold_of_row']), masks[subset],
                           'auprc_norm')

    print('\n=== 2. PER-FOLD-MEAN AUPRC_norm ===')
    scores = {}
    for m in MODELS:
        print(f'\n{m}/{NODE_FEATURES}')
        print(f'{"seed":>6}{"scr pooled":>12}{"scr scramb":>12}{"diff":>8}'
              f'{"ind pooled":>13}{"ind scramb":>12}{"diff":>8}')
        rows = []
        for s in SEEDS:
            row = [fm(runs[(m, s, rule)], sub)
                   for sub in SUBSETS for rule in RULES]
            rows.append(row)
            scores[(m, s)] = row
            print(f'{s:>6}{row[0]:>12.3f}{row[1]:>12.3f}{row[1] - row[0]:>+8.3f}'
                  f'{row[2]:>13.3f}{row[3]:>12.3f}{row[3] - row[2]:>+8.3f}')
        a = np.array(rows)
        d = np.column_stack([a[:, 1] - a[:, 0], a[:, 3] - a[:, 2]])
        for name, fn, fmt in (('mean', lambda x: x.mean(0), '>+8.3f'),
                              ('sd', lambda x: x.std(0, ddof=1), '>8.3f')):
            v, dv = fn(a), fn(d)
            print(f'{name:>6}{v[0]:>12.3f}{v[1]:>12.3f}{dv[0]:{fmt}}'
                  f'{v[2]:>13.3f}{v[3]:>12.3f}{dv[1]:{fmt}}')
    chance = [M.chance_level(y, np.asarray(runs[(MODELS[0], s, 'pooled')]
                                           ['fold_of_row']),
                             masks['scramble'], 'auprc_norm', seed=s)
              for s in SEEDS]
    print(f'\nchance on scramble (random predictions, these folds): mean '
          f'{np.mean([c["mean"] for c in chance]):.3f}, 95th pct '
          f'{np.mean([c["p95"] for c in chance]):.3f} (averaged over seeds)')

    # ------------------------------------------ 3. paired bootstraps
    tasks = []
    for level in ('peptide', 'family'):
        for sub in SUBSETS:
            for m in MODELS:
                for s in SEEDS:
                    a, b = runs[(m, s, 'scramble')], runs[(m, s, 'pooled')]
                    tasks.append((level, sub, m, s, y,
                                  np.asarray(a['oof_proba']),
                                  np.asarray(b['oof_proba']), masks[sub],
                                  np.asarray(b['fold_of_row'])))
    with Pool(min(len(tasks), os.cpu_count() or 1)) as pool:
        boot = dict(pool.map(_bootstrap, tasks))

    print('\n=== 3. PAIRED BOOTSTRAP, scramble rule minus pooled rule '
          f'(auprc_norm, {N_BOOT} resamples; * = CI excludes zero) ===')
    for sub in SUBSETS:
        print(f'\n{sub.upper()} subset')
        print(f'{"model":<8}{"seed":>5}  {"peptide d [95% CI]":>28}'
              f'  {"family d [95% CI]":>28}')
        for m in MODELS:
            resolved = {'peptide': [], 'family': []}
            for s in SEEDS:
                cells = []
                for level in ('peptide', 'family'):
                    r = boot[(level, sub, m, s)]
                    lo, hi = r['ci']
                    ok = not (lo <= 0 <= hi)
                    resolved[level].append((ok, r['difference']))
                    cells.append(f'{r["difference"]:+.3f} [{lo:+.3f}, {hi:+.3f}]'
                                 + ('*' if ok else ' '))
                print(f'{m:<8}{s:>5}  {cells[0]:>28}  {cells[1]:>28}')
            for level in ('peptide', 'family'):
                hits = [d for ok, d in resolved[level] if ok]
                direction = ('' if not hits else
                             f' ({sum(d > 0 for d in hits)} favour scramble, '
                             f'{sum(d < 0 for d in hits)} favour pooled)')
                print(f'{"":<8}{"":>5}  {level}-level resolved: '
                      f'{len(hits)}/{len(SEEDS)} seeds{direction}')

    # ---------------------------------------------------- 4. best epochs
    print('\n=== 4. KEPT (BEST) EPOCH, 1-based, max 200, patience 30 ===')
    print(f'{"model":<8}{"rule":<10}{"median":>8}{"IQR":>14}{"min-max":>10}'
          f'   per-seed medians')
    epochs = {}
    for m in MODELS:
        for rule in RULES:
            per_seed = [[f['best_epoch'] for f in runs[(m, s, rule)]['fold_info']]
                        for s in SEEDS]
            flat = [e for seed_eps in per_seed for e in seed_eps]
            none = sum(e is None for e in flat)
            v = np.array([e for e in flat if e is not None], float)
            epochs[(m, rule)] = v
            q1, q3 = np.percentile(v, [25, 75])
            print(f'{m:<8}{rule:<10}{np.median(v):>8.1f}'
                  f'{f"[{q1:.0f}, {q3:.0f}]":>14}'
                  f'{f"{v.min():.0f}-{v.max():.0f}":>10}   '
                  + ' '.join(f'{np.median([e for e in se if e is not None]):.0f}'
                             for se in per_seed)
                  + (f'  ({none} fold(s) never scored)' if none else ''))

    # ------------------------------------- consistency with earlier runs
    print('\n=== CHECK: fresh pooled-rule runs vs earlier saved default runs ===')
    for m in MODELS:
        diffs = []
        for s in SEEDS:
            old = _latest_saved(m, s)
            if old is None or old['y'] != y.tolist():
                diffs.append('--')
                continue
            d = np.max(np.abs(np.asarray(old['oof_proba'])
                              - np.asarray(runs[(m, s, 'pooled')]['oof_proba'])))
            diffs.append(f'{d:.1e}')
        print(f'{m:<8} max |oof difference| per seed: {", ".join(diffs)}')

    record = {
        'scores': {f'{m}/seed{s}': dict(zip(
            ['scramble_pooled', 'scramble_scramble',
             'independent_pooled', 'independent_scramble'], v))
            for (m, s), v in scores.items()},
        'bootstrap': {'/'.join(map(str, k)): v for k, v in boot.items()},
        'best_epoch_median': {f'{m}/{rule}': float(np.median(v))
                              for (m, rule), v in epochs.items()},
        'composition': {str(s): c for s, c in composition.items()},
    }
    _atomic_write(os.path.join(OUT_DIR, 'summary.json'), record)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--summary', action='store_true',
                   help='tables and paired bootstraps from recorded runs')
    args = p.parse_args()
    return summary() if args.summary else run()


if __name__ == '__main__':
    sys.exit(main())
