#!/usr/bin/env python
"""
The label-permutation control in resumable chunks.

``run_experiment.py --permutation-test`` writes nothing until all draws finish.
Here each draw is saved as it lands and ``--finalize`` assembles the same file
``permutation_test`` would write. Draw ``i`` uses seed ``seed + 1 + i`` and the
pipeline is deterministic, so chunking, order and workers change no value.
Only the ``--shuffle-within`` subset is preserved; the others are marked
``structure_preserved: false``. Development split only.

Usage
-----
    python scripts/permutation_chunked.py --seed 1 --status
    python scripts/permutation_chunked.py --seed 1 --draws 0-19 --workers 4   # safe to interrupt
    python scripts/permutation_chunked.py --seed 1 --draws all --workers 4    # everything missing
    python scripts/permutation_chunked.py --seed 1 --finalize                 # once all are present
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.config import RESULTS_DIR                              # noqa: E402
from llps.data.loading import load_dataset                       # noqa: E402
from llps.evaluation import metrics as M                         # noqa: E402
from llps.evaluation.protocol import run_experiment              # noqa: E402
from llps.evaluation.reporting import save_permutation           # noqa: E402

#: A subdirectory, so the ``results/*.json`` globs elsewhere never see draws.
WORK_ROOT = os.path.join(RESULTS_DIR, 'permutation_work')

_G: dict = {}


def per_fold_norm(result) -> dict:
    """Per-fold mean auprc_norm per subset -- the statistic the control uses."""
    summary = M.summarise_per_fold(result.per_fold, 'auprc_norm')
    return {tag: summary[tag]['mean'] for tag in summary}


def workdir(model: str, node_features: str, seed: int) -> str:
    return os.path.join(WORK_ROOT, f'{model}_{node_features}_loso_seed{seed}')


def _init(cfg):
    _G['cfg'] = cfg
    _G['data'] = load_dataset(split='dev')


def _draw(i: int) -> int:
    """Compute null draw ``i`` and persist it. Returns i."""
    cfg = _G['cfg']
    path = os.path.join(cfg['dir'], 'draws', f'{i:04d}.json')
    if os.path.exists(path):
        return i
    r = run_experiment(_G['data'], cfg['model'], None, 'loso',
                       seed=cfg['seed'] + 1 + i,
                       node_features=cfg['node_features'],
                       shuffle_labels=True,
                       shuffle_within=cfg['preserved'])
    payload = {'draw': i,
               'norm': per_fold_norm(r),
               'pooled_auprc': {tag: r.pooled[tag]['auprc'] for tag in r.pooled}}
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)          # atomic
    return i


def ensure_observed(cfg) -> dict:
    """The real (pre-shuffle) run. Computed once, then cached in the work dir."""
    path = os.path.join(cfg['dir'], 'observed.json')
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    data = load_dataset(split='dev')
    r = run_experiment(data, cfg['model'], None, 'loso', seed=cfg['seed'],
                       node_features=cfg['node_features'])
    payload = {'norm': per_fold_norm(r),
               'pooled': {tag: {'auprc': r.pooled[tag]['auprc'],
                                'floor': r.pooled[tag]['floor']}
                          for tag in r.pooled},
               'y': np.asarray(r.y).tolist(),
               'fold_of_row': np.asarray(r.fold_of_row).tolist(),
               'config': r.config,
               'tags': list(r.per_fold_summary)}
    with open(path, 'w') as fh:
        json.dump(payload, fh)
    return payload


def done_draws(cfg) -> list[int]:
    d = os.path.join(cfg['dir'], 'draws')
    if not os.path.isdir(d):
        return []
    return sorted(int(f[:-5]) for f in os.listdir(d) if f.endswith('.json'))


def _finalize(cfg, n_permutations: int) -> str:
    """Assemble the draws into the same structure permutation_test returns."""
    have = done_draws(cfg)
    if len(have) < n_permutations:
        print(f'only {len(have)}/{n_permutations} draws present; run more '
              'chunks first')
        return ''
    observed = ensure_observed(cfg)
    draws = []
    for i in have[:n_permutations]:
        with open(os.path.join(cfg['dir'], 'draws', f'{i:04d}.json')) as fh:
            draws.append(json.load(fh))

    data = load_dataset(split='dev')
    masks = data.subset_masks()
    y = np.asarray(observed['y'])
    fold_of_row = np.asarray(observed['fold_of_row'])

    out = {}
    for tag in observed['tags']:
        obs = observed['norm'][tag]
        vals = np.array([d['norm'][tag] for d in draws], dtype=float)
        pooled_vals = np.array([d['pooled_auprc'][tag] for d in draws], dtype=float)
        finite = vals[np.isfinite(vals)]
        chance = M.chance_level(y, fold_of_row, masks.get(tag), 'auprc_norm',
                                seed=cfg['seed'])
        out[tag] = {
            'metric': 'auprc_norm (per-fold mean)',
            'structure_preserved': (tag == cfg['preserved']),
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
            'pooled_observed': observed['pooled'][tag]['auprc'],
            'pooled_floor': observed['pooled'][tag]['floor'],
            'pooled_null_mean': float(np.nanmean(pooled_vals)),
        }
    out['_config'] = {
        'preserved_subset': cfg['preserved'],
        'model': cfg['model'], 'features': None,
        'node_features': cfg['node_features'],
        'protocol': 'loso', 'seed': cfg['seed'],
        'n_permutations': int(n_permutations),
        'observed_config': observed['config'],
    }
    return save_permutation(out)


def parse_draws(spec: str, n: int, have: list[int]) -> list[int]:
    if spec == 'all':
        return [i for i in range(n) if i not in set(have)]
    if '-' in spec:
        lo, hi = spec.split('-', 1)
        wanted = range(int(lo), int(hi) + 1)
    else:
        wanted = [int(spec)]
    return [i for i in wanted if 0 <= i < n and i not in set(have)]


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--model', default='rgcn')
    p.add_argument('--node-features', default='onehot')
    p.add_argument('--n-permutations', type=int, default=200)
    p.add_argument('--shuffle-within', default='scramble',
                   choices=['full', 'scramble', 'independent'])
    p.add_argument('--draws', help='"0-19", "7", or "all" (everything missing)')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--status', action='store_true')
    p.add_argument('--finalize', action='store_true')
    args = p.parse_args()

    cfg = {'model': args.model, 'node_features': args.node_features,
           'seed': args.seed, 'preserved': args.shuffle_within,
           'dir': workdir(args.model, args.node_features, args.seed)}
    os.makedirs(os.path.join(cfg['dir'], 'draws'), exist_ok=True)

    label = f"{args.model}/{args.node_features} seed {args.seed}"

    if args.status:
        have = done_draws(cfg)
        obs = os.path.exists(os.path.join(cfg['dir'], 'observed.json'))
        print(f'{label}: observed={"cached" if obs else "MISSING"}  '
              f'draws={len(have)}/{args.n_permutations}')
        missing = [i for i in range(args.n_permutations) if i not in set(have)]
        if missing:
            print(f'  next missing: {missing[:8]}{" ..." if len(missing) > 8 else ""}')
        else:
            print('  complete; run --finalize')
        return 0

    if args.finalize:
        path = _finalize(cfg, args.n_permutations)
        if path:
            print(f'wrote {path}')
        return 0 if path else 1

    if not args.draws:
        p.error('give --draws, --status or --finalize')

    ensure_observed(cfg)

    have = done_draws(cfg)
    todo = parse_draws(args.draws, args.n_permutations, have)
    if not todo:
        print(f'{label}: nothing to do ({len(have)}/{args.n_permutations} '
              'draws present)')
        return 0
    print(f'{label}: {len(todo)} draw(s) on {args.workers} worker(s), '
          f'{len(have)}/{args.n_permutations} already done', flush=True)

    def report(k: int) -> None:
        if k % 10 == 0 or k == len(todo):
            print(f'  {k}/{len(todo)} draws done', flush=True)

    if args.workers > 1:
        # spawn: the observed run above started an OpenMP pool, and forked
        # children would inherit it and hang
        ctx = get_context('spawn')
        with ctx.Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
            for k, _ in enumerate(pool.imap_unordered(_draw, todo), 1):
                report(k)
    else:
        _init(cfg)
        for k, i in enumerate(todo, 1):
            _draw(i)
            report(k)

    have = done_draws(cfg)
    print(f'{label}: {len(have)}/{args.n_permutations} draws present'
          + ('; run --finalize' if len(have) >= args.n_permutations else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
