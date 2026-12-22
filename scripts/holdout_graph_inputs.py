#!/usr/bin/env python
"""
Held-out evaluation of RGCN and GIN with ESM-2 and with Meiler node features.

On development these were RGCN's two highest-scoring inputs, but the selection
kept one-hot identity, the simplest, as it could not separate them from it.
These four setups test that choice on the held-out families. Declared on
2026-12-12, before any ran, and all reported whatever they score. They ran after the three original setups' held-out results
were known, and this script never writes to ``holdout_log.jsonl``.

Same code path and run recording as ``holdout_fairness.py``. ``--compare``
bootstraps each setup against its identity counterpart and against rf/dpc.

Usage:
    python scripts/holdout_graph_inputs.py --confirm     # run / resume
    python scripts/holdout_graph_inputs.py --summary     # table, fits nothing
    python scripts/holdout_graph_inputs.py --compare     # paired bootstrap
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate_holdout import evaluate  # noqa: E402
from holdout_fairness import (N_BOOT, SEEDS, _check_environment,  # noqa: E402
                              _reference_runs, _scores)
from holdout_seed_sensitivity import (EXPECTED_FINGERPRINT,  # noqa: E402
                                      _atomic_write, _load_run)
from llps.config import RESULTS_DIR  # noqa: E402
from llps.data import holdout as H  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402

OUT_DIR = os.path.join(RESULTS_DIR, 'holdout_graph_inputs')
COMPARE_PATH = os.path.join(RESULTS_DIR, 'holdout_graph_inputs_bootstrap.json')
P95 = {'scramble': 0.350, 'independent': 0.306}

#: Declared on 2026-12-12: (model, node_features).
SETUPS = [('rgcn', 'esm2'), ('rgcn', 'meiler'), ('gine', 'esm2'),
          ('gine', 'meiler')]
#: (candidate, reference); difference is candidate minus reference.
COMPARISONS = [('rgcn/esm2', 'rgcn/onehot'), ('rgcn/meiler', 'rgcn/onehot'),
               ('gine/esm2', 'gine/onehot'), ('gine/meiler', 'gine/onehot'),
               ('rgcn/esm2', 'rf/dpc'), ('rgcn/meiler', 'rf/dpc'),
               ('gine/esm2', 'rf/dpc'), ('gine/meiler', 'rf/dpc')]
TAG = {
    'analysis': 'graph_inputs',
    'declared': '2026-12-12',
    'preregistered': False,
    'note': ('Leading alternative node features for the carried graph '
             'architectures, declared before running and reported whatever '
             'they score. Run after the held-out results of the three '
             'setups in holdout_log.jsonl were known.'),
}


def label(setup) -> str:
    return '/'.join(setup)


def _run_path(setup, seed: int) -> str:
    return os.path.join(OUT_DIR, f'{"_".join(setup)}_seed{seed}.json')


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
        model, node_features = setup
        record = evaluate(model, None, node_features, seed)
        record.update(TAG)
        _atomic_write(_run_path(setup, seed), record)      # record, then look
        s = record['scores']['scramble']
        print(f'{label(setup)} seed {seed}: scramble auprc_norm '
              f'{s["auprc_norm"]:.3f}', flush=True)
    print('all runs recorded; --summary for the table, --compare for '
          'comparisons')
    return 0


def all_runs() -> dict[str, dict[int, dict]]:
    runs = {name: _reference_runs(name)
            for name in ('rf/dpc', 'rgcn/onehot', 'gine/onehot')}
    for setup in SETUPS:
        runs[label(setup)] = {seed: r for seed in SEEDS
                              if (r := _load_run(_run_path(setup, seed)))}
    return runs


def summary() -> int:
    runs = all_runs()
    print('Held-out split, floor-corrected AUPRC. Scrambles: 13 positives, 22 '
          'scrambles, 95th percentile of chance 0.350. Independent: 28 '
          'negatives, 0.306. rf/dpc, rgcn/onehot, gine/onehot: seed 0 the '
          'original run, seeds 1-4 refitted by holdout_seed_sensitivity.py.\n')
    hdr = (f'{"setup":<14}{"n":>3}{"scr mean":>10}{"min":>8}{"max":>8}'
           f'{"> p95":>7}{"seed 0":>8}{"scr AUROC":>11}{"ind mean":>10}'
           f'{"ind AUROC":>11}')
    print(hdr)
    print('-' * len(hdr))
    for name, by_seed in runs.items():
        if not by_seed:
            print(f'{name:<14}  (no runs)')
            continue
        get = lambda sub, k: [r['scores'][sub][k] for r in by_seed.values()]
        sn = get('scramble', 'auprc_norm')
        print(f'{name:<14}{len(sn):>3}{np.mean(sn):>10.3f}{min(sn):>8.3f}'
              f'{max(sn):>8.3f}{sum(v > P95["scramble"] for v in sn):>5}/{len(sn)}'
              f'{by_seed[0]["scores"]["scramble"]["auprc_norm"] if 0 in by_seed else float("nan"):>8.3f}'
              f'{np.mean(get("scramble", "auroc")):>11.3f}'
              f'{np.mean(get("independent", "auprc_norm")):>10.3f}'
              f'{np.mean(get("independent", "auroc")):>11.3f}')
        print(f'{"":<14}   per seed, scrambles: '
              + ' '.join(f'{v:+.3f}' for v in sn))
    return 0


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
        print(f'{cand:<12} - {ref:<12} mean d {mean:+.3f}  '
              f'settled {k}/{len(rows)}  {cis}')
    with open(COMPARE_PATH, 'w') as fh:
        json.dump({'analysis': 'graph_inputs_holdout_bootstrap',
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
