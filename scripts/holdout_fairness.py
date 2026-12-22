#!/usr/bin/env python
"""
Held-out evaluation of the design controls.

They separate the input from the learner in the forest-versus-graph
comparison: ``mlp/dpc``, forests on ``wl``, ``patpairs`` and ``dpc-patpairs``
features, the hybrid at full size and at the neural budget, and
``extratrees/dpc``.
Declared on 2026-12-03, before any ran, and all scored whatever their
development score. Not part of the 2026-09-10 declaration: this script never
writes to ``holdout_log.jsonl``.

Same code path as every held-out run (:func:`evaluate_holdout.evaluate`), at
seeds 0-4. Each run is written atomically to ``results/holdout_fairness/``
before its score is printed; re-running skips recorded runs. ``--compare``
runs the paired peptide bootstrap on the 35 scramble-subset peptides from
saved predictions, refitting nothing.

Usage:
    python scripts/holdout_fairness.py --confirm     # run / resume
    python scripts/holdout_fairness.py --summary     # table, fits nothing
    python scripts/holdout_fairness.py --compare     # paired bootstrap
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate_holdout import _read_log, evaluate  # noqa: E402
from holdout_seed_sensitivity import (EXPECTED_FINGERPRINT, OUT_DIR as  # noqa: E402
                                      POSTHOC_DIR, _atomic_write, _load_run)
from llps.config import RESULTS_DIR  # noqa: E402
from llps.data import holdout as H  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402

OUT_DIR = os.path.join(RESULTS_DIR, 'holdout_fairness')
COMPARE_PATH = os.path.join(RESULTS_DIR, 'holdout_fairness_bootstrap.json')
SEEDS = (0, 1, 2, 3, 4)
N_BOOT = 2000

#: Declared on 2026-12-03: (model, features, node_features).
#: Node features are ignored by the feature models and by mlp.
SETUPS = [
    ('mlp', 'dpc', 'onehot'),
    ('rf', 'wl', 'descriptors'),
    ('extratrees', 'wl', 'descriptors'),
    ('hybrid-small', 'dpc', 'onehot'),
    ('rf', 'patpairs', 'descriptors'),
    ('extratrees', 'patpairs', 'descriptors'),
    ('rf', 'dpc-patpairs', 'descriptors'),
    ('extratrees', 'dpc-patpairs', 'descriptors'),
    ('hybrid', 'dpc', 'onehot'),
    ('extratrees', 'dpc', 'descriptors'),
]
#: The pre-registered setups, reused as references and never refitted here.
REFERENCES = {'rf/dpc': ('rf', None), 'rgcn/onehot': ('rgcn', 'onehot'),
              'gine/onehot': ('gine', 'onehot')}
#: (candidate, reference); difference is candidate minus reference.
COMPARISONS = [
    ('mlp/dpc', 'rf/dpc'),
    ('rf/wl', 'rf/dpc'),
    ('extratrees/wl', 'extratrees/dpc'),
    ('rf/wl', 'gine/onehot'),
    ('rf/wl', 'rgcn/onehot'),
    ('mlp/dpc', 'gine/onehot'),
    ('hybrid-small/dpc/onehot', 'gine/onehot'),
    ('hybrid-small/dpc/onehot', 'rf/dpc'),
    ('rf/dpc-patpairs', 'rf/dpc'),
    ('extratrees/dpc-patpairs', 'extratrees/dpc'),
    ('hybrid/dpc/onehot', 'gine/onehot'),
    ('hybrid/dpc/onehot', 'rf/dpc'),
    ('extratrees/dpc', 'rf/dpc'),
]
TAG = {
    'analysis': 'fairness_controls',
    'declared': '2026-12-03',
    'preregistered': False,
    'note': ('Design control declared before running and scored whatever it '
             'showed. NOT one of the three setups declared on 2026-09-10, '
             'which are in holdout_log.jsonl.'),
}


def label(model: str, features: str, node_features: str) -> str:
    if model in ('mlp', 'rf', 'extratrees'):
        return f'{model}/{features}'
    return f'{model}/{features}/{node_features}'


def _run_path(setup, seed: int) -> str:
    return os.path.join(OUT_DIR, f'{label(*setup).replace("/", "_")}_seed{seed}.json')


def _check_environment() -> bool:
    from llps.config import environment_manifest
    env = environment_manifest()
    for r in _read_log():
        if r['seed'] != 0:
            continue
        diff = {k: (env.get(k), v) for k, v in r['manifest'].items()
                if k != 'git_commit' and env.get(k) != v}
        if diff:
            print(f'environment differs from the seed-0 {r["model"]} run '
                  f'(now, then): {diff}\nActivate the llps-graph env.')
            return False
    return True


def run() -> int:
    fp = H.load().fingerprint
    if fp != EXPECTED_FINGERPRINT:
        print(f'holdout fingerprint {fp} != {EXPECTED_FINGERPRINT}; refusing.')
        return 1
    if not _check_environment():
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)
    todo = [(s, seed) for seed in SEEDS for s in SETUPS
            if _load_run(_run_path(s, seed)) is None]
    print(f'{len(SETUPS) * len(SEEDS) - len(todo)} run(s) recorded, '
          f'{len(todo)} to go')
    for setup, seed in todo:
        record = evaluate(*setup, seed)
        record.update(TAG)
        _atomic_write(_run_path(setup, seed), record)      # record, then look
        s = record['scores']['scramble']
        print(f'{label(*setup)} seed {seed}: scramble auprc_norm '
              f'{s["auprc_norm"]:.3f}', flush=True)
    print('all runs recorded; --summary for the table, --compare for '
          'comparisons')
    return 0


def _reference_runs(name: str) -> dict[int, dict]:
    model, node_features = REFERENCES[name]
    out = {}
    for r in _read_log():
        if r['seed'] == 0 and r['model'] == model:
            out[0] = r
    for seed in SEEDS[1:]:
        r = _load_run(os.path.join(POSTHOC_DIR, f'{model}_seed{seed}.json'))
        if r is not None:
            out[seed] = r
    return out


def all_runs() -> dict[str, dict[int, dict]]:
    runs = {name: _reference_runs(name) for name in REFERENCES}
    for setup in SETUPS:
        runs[label(*setup)] = {seed: r for seed in SEEDS
                               if (r := _load_run(_run_path(setup, seed)))}
    return runs


def summary() -> int:
    runs = all_runs()
    print('Held-out split, scramble subset (13 positives, 22 scrambles). '
          'Chance 0.092, 95th percentile 0.350. sd uses ddof=1. rf/dpc, '
          'rgcn/onehot, gine/onehot: seed 0 pre-registered, seeds 1-4 '
          'refitted by holdout_seed_sensitivity.py.\n')
    hdr = (f'{"setup":<26}{"n":>3}{"scr norm":>10}{"sd":>7}{"min":>8}'
           f'{"max":>8}{"> p95":>7}{"scr AUROC":>11}{"ind norm":>10}')
    print(hdr)
    print('-' * len(hdr))
    for name, by_seed in runs.items():
        if not by_seed:
            print(f'{name:<26}  (no runs)')
            continue
        sn = [r['scores']['scramble']['auprc_norm'] for r in by_seed.values()]
        sa = [r['scores']['scramble']['auroc'] for r in by_seed.values()]
        ind = [r['scores']['independent']['auprc_norm'] for r in by_seed.values()]
        print(f'{name:<26}{len(sn):>3}{np.mean(sn):>10.3f}'
              f'{np.std(sn, ddof=1) if len(sn) > 1 else float("nan"):>7.3f}'
              f'{min(sn):>8.3f}{max(sn):>8.3f}{sum(v > 0.350 for v in sn):>5}/{len(sn)}'
              f'{np.mean(sa):>11.3f}{np.mean(ind):>10.3f}')
    return 0


def _scores(y, p) -> tuple[float, float]:
    auprc = average_precision_score(y, p)
    floor = y.mean()
    return auprc, (auprc - floor) / (1 - floor)


def compare() -> int:
    test = load_dataset(split='test')
    mask = test.subset_masks()['scramble']
    y = test.y[mask]
    assert len(y) == 35 and y.sum() == 13, (len(y), y.sum())
    runs = all_runs()
    results = {}
    print('Paired peptide bootstrap, held-out scramble subset, '
          f'{N_BOOT} resamples per seed. d = candidate minus reference; '
          '* = 95% interval excludes zero.')
    for cand, ref in COMPARISONS:
        rows = []
        for seed in SEEDS:
            rc, rr = runs[cand].get(seed), runs[ref].get(seed)
            if rc is None or rr is None:
                continue
            for r in (rc, rr):
                assert r['y'] == test.y.tolist(), 'labels differ'
            pc, pr = (np.asarray(r['proba'])[mask] for r in (rc, rr))
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
            idx = idx[[0 < y[i].sum() < len(i) for i in idx]]
            diffs = np.array([_scores(y[i], pc[i])[1] - _scores(y[i], pr[i])[1]
                              for i in idx])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append({'seed': seed,
                         'observed': float(_scores(y, pc)[1] - _scores(y, pr)[1]),
                         'bootstrap_mean': float(diffs.mean()),
                         'pi95': [float(lo), float(hi)],
                         'excludes_zero': bool(lo > 0 or hi < 0)})
        results[f'{cand} - {ref}'] = rows
        k = sum(r['excludes_zero'] for r in rows)
        mean = np.mean([r['observed'] for r in rows]) if rows else float('nan')
        cis = ' '.join('[{:+.2f},{:+.2f}]{}'.format(*r['pi95'],
                       '*' if r['excludes_zero'] else '') for r in rows)
        print(f'{cand:<24} - {ref:<16} mean d {mean:+.3f}  '
              f'resolved {k}/{len(rows)}  {cis}')
    with open(COMPARE_PATH, 'w') as fh:
        json.dump({'analysis': 'fairness_controls_holdout_bootstrap',
                   'declared': TAG['declared'], 'preregistered': False,
                   'subset': 'scramble', 'difference': 'candidate - reference',
                   'n_boot_requested': N_BOOT, 'results': results}, fh, indent=1)
    print(f'written to {COMPARE_PATH}')
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--confirm', action='store_true',
                   help='required to fit and score on the held-out split')
    p.add_argument('--summary', action='store_true', help='table; fits nothing')
    p.add_argument('--compare', action='store_true',
                   help='paired bootstrap from saved predictions; fits nothing')
    args = p.parse_args()
    if args.summary:
        return summary()
    if args.compare:
        return compare()
    if not args.confirm:
        print(f'Would fit and score {len(SETUPS)} setups x {len(SEEDS)} seeds '
              'on the held-out split. Re-run with '
              '--confirm.')
        return 1
    return run()


if __name__ == '__main__':
    sys.exit(main())
