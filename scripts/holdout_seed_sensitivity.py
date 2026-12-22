#!/usr/bin/env python
"""
POST-HOC held-out seed sensitivity. Not part of the pre-registered evaluation.

The three declared setups were fitted at seed 0 and scored once on the held-out
split (``results/holdout_log.jsonl``, 2026-09-10); this script never touches
that log. Here they are refitted at seeds 1-4 through the same code path
(:func:`evaluate_holdout.evaluate`) to show how much the held-out scores move
with the seed. Nothing here may be used to select a model or a seed.

Each run is written atomically (temp file, fsync, rename) before its score is
printed, so no score is seen unrecorded. Re-running skips recorded runs.

Usage:
    python scripts/holdout_seed_sensitivity.py --confirm     # run / resume
    python scripts/holdout_seed_sensitivity.py --summary     # table, fits nothing
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate_holdout import LOG_PATH, _read_log, evaluate  # noqa: E402
from llps.config import RESULTS_DIR  # noqa: E402
from llps.data import holdout as H  # noqa: E402

OUT_DIR = os.path.join(RESULTS_DIR, 'holdout_posthoc_seed_sensitivity')

#: The three declared setups as passed on 2026-09-10, CLI defaults included.
SETUPS = [
    ('rf', 'dpc', 'descriptors'),
    ('rgcn', 'dpc', 'onehot'),
    ('gine', 'dpc', 'onehot'),
]
POSTHOC_SEEDS = [1, 2, 3, 4]
#: Fingerprint of the split the seed-0 runs were scored on.
EXPECTED_FINGERPRINT = '07965f489fa5853f'
#: 95th percentile of chance, held-out scramble auprc_norm: 0.350 as specified
#: for this analysis, 0.351 from a separate 20,000-draw estimate.
CHANCE_P95 = (0.350, 0.351)

POSTHOC_TAG = {
    'analysis': 'posthoc_seed_sensitivity',
    'preregistered': False,
    'note': ('POST-HOC seed-sensitivity refit. NOT the pre-registered held-out '
             'result, which is the seed-0 entry in holdout_log.jsonl.'),
}


def _run_path(model: str, seed: int) -> str:
    return os.path.join(OUT_DIR, f'{model}_seed{seed}.json')


def _load_run(path: str) -> dict | None:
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


def _setup_label(model, features, node_features):
    return f'{model}/{features if model == "rf" else node_features}'


def run() -> int:
    fp = H.load().fingerprint
    if fp != EXPECTED_FINGERPRINT:
        print(f'holdout fingerprint {fp} != {EXPECTED_FINGERPRINT} (seed 0); '
              'refusing to run on a different split.')
        return 1
    # the same code path includes the same libraries as seed 0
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
            return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    todo = [(s, seed) for seed in POSTHOC_SEEDS for s in SETUPS
            if _load_run(_run_path(s[0], seed)) is None]
    done = len(SETUPS) * len(POSTHOC_SEEDS) - len(todo)
    print(f'{done} run(s) recorded, {len(todo)} to go')

    for (model, features, node_features), seed in todo:
        label = _setup_label(model, features, node_features)
        record = evaluate(model, features, node_features, seed)
        record.update(POSTHOC_TAG)
        _atomic_write(_run_path(model, seed), record)     # record, then look
        s = record['scores']['scramble']
        print(f'{label} seed {seed} (post hoc): scramble auprc_norm '
              f'{s["auprc_norm"]:.3f}', flush=True)
    print('all post-hoc runs recorded; table with --summary')
    return 0


def summary() -> int:
    seed0 = {r['model']: r for r in _read_log() if r['seed'] == 0}
    rows_by_model = {}
    for model, features, node_features in SETUPS:
        rows = [(0, seed0.get(model), 'pre-registered')]
        rows += [(seed, _load_run(_run_path(model, seed)), 'post hoc')
                 for seed in POSTHOC_SEEDS]
        rows_by_model[_setup_label(model, features, node_features)] = rows

    print('Held-out seed sensitivity: seed 0 pre-registered, seeds 1-4 POST HOC. '
          'sd uses ddof=1; CI is the bootstrap 95% CI on raw scramble AUPRC.\n')
    hdr = (f"{'setup':<14}{'seed':>5}  {'status':<15}{'scr norm':>9}"
           f"{'scr AUPRC':>10}{'95% CI':>17}{'ind norm':>9}{'ind AUROC':>10}")
    print(hdr)
    print('-' * len(hdr))
    for label, rows in rows_by_model.items():
        vals = {k: [] for k in ('sn', 'sa', 'in', 'ia')}
        for seed, r, status in rows:
            if r is None:
                print(f'{label:<14}{seed:>5}  {"MISSING":<15}')
                continue
            sc, ind = r['scores']['scramble'], r['scores']['independent']
            lo, hi = sc['auprc_ci']
            print(f'{label:<14}{seed:>5}  {status:<15}{sc["auprc_norm"]:>9.3f}'
                  f'{sc["auprc"]:>10.3f}{f"[{lo:.3f}, {hi:.3f}]":>17}'
                  f'{ind["auprc_norm"]:>9.3f}{ind["auroc"]:>10.3f}')
            vals['sn'].append(sc['auprc_norm'])
            vals['sa'].append(sc['auprc'])
            vals['in'].append(ind['auprc_norm'])
            vals['ia'].append(ind['auroc'])
        n = len(vals['sn'])
        for name, fn in (('mean', np.mean),
                         ('sd', lambda v: np.std(v, ddof=1) if len(v) > 1
                          else float('nan')),
                         ('min', np.min), ('max', np.max)):
            if not n:
                break
            print(f'{"":<14}{name:>5}  {f"(n={n})":<15}'
                  f'{fn(vals["sn"]):>9.3f}{fn(vals["sa"]):>10.3f}{"":>17}'
                  f'{fn(vals["in"]):>9.3f}{fn(vals["ia"]):>10.3f}')
        if not label.startswith('rf/'):
            for thr in CHANCE_P95:
                k = sum(v > thr for v in vals['sn'])
                print(f'{"":<21}scramble auprc_norm > {thr:.3f}: '
                      f'{k}/{n} seeds')
        print()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--confirm', action='store_true',
                   help='required to fit and score: this reuses the holdout')
    p.add_argument('--summary', action='store_true',
                   help='print the table from recorded runs; fits nothing')
    args = p.parse_args()
    if args.summary:
        return summary()
    if not args.confirm:
        print('Would refit rf/dpc, rgcn/onehot and gine/onehot at seeds '
              f'{POSTHOC_SEEDS} on the held-out split. Re-run with --confirm.')
        return 1
    return run()


if __name__ == '__main__':
    sys.exit(main())
