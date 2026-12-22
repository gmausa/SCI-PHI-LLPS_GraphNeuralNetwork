#!/usr/bin/env python
"""
Final evaluation on the held-out test set. Run once, at the end.

Fits the model on the whole development split and scores the test split, with
bootstrap CIs. Requires ``--confirm``, and every evaluation is appended to
``results/holdout_log.jsonl``, with a warning when the same configuration was
evaluated before.

Usage:
    python scripts/evaluate_holdout.py --model rf --features dpc --confirm
    python scripts/evaluate_holdout.py --model gine --node-features meiler --confirm
    python scripts/evaluate_holdout.py --log        # show prior evaluations
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.config import RESULTS_DIR, environment_manifest  # noqa: E402
from llps.data import holdout as H  # noqa: E402
from llps.data.features import get_extractor  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402
from llps.data.splits import inner_validation_split  # noqa: E402
from llps.evaluation import metrics as M  # noqa: E402
from llps.evaluation.reporting import SUBSETS  # noqa: E402
from llps.models.base import REGISTRY, get_model  # noqa: E402
from llps.progress import task  # noqa: E402

LOG_PATH = os.path.join(RESULTS_DIR, 'holdout_log.jsonl')


def _read_log() -> list[dict]:
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _slice(rep, idx):
    if isinstance(rep, np.ndarray):
        return rep[idx]
    return [rep[i] for i in idx]


def evaluate(model_name: str, features: str | None, node_features: str,
             seed: int) -> dict:
    """Fit on all of development, predict the test split once."""
    with task(f'holdout eval: {model_name}'):
        return _evaluate(model_name, features, node_features, seed)


def _evaluate(model_name: str, features: str | None, node_features: str,
              seed: int) -> dict:
    dev = load_dataset(split='dev')
    test = load_dataset(split='test')
    cls = REGISTRY[model_name]
    representation = cls.representation
    uses_graphs = representation in ('graphs', 'hybrid')
    uses_features = representation in ('features', 'hybrid')

    params = {}
    extractor = None
    if uses_features:
        extractor = get_extractor(features)
        extractor.fit(dev.sequences)                  # DEVELOPMENT ONLY
        params['feature_names'] = extractor.feature_names

    if uses_graphs:
        from llps.data.graphs import build_graphs
        from llps.evaluation.protocol import _attach_dense_features
        dev_graphs = build_graphs(dev, node_features=node_features)
        test_graphs = build_graphs(test, node_features=node_features)
        if representation == 'hybrid':
            dev_graphs = _attach_dense_features(
                dev_graphs, extractor.transform(dev.sequences))
            test_graphs = _attach_dense_features(
                test_graphs, extractor.transform(test.sequences))

        model = get_model(model_name, seed=seed, **params)
        # early stopping on a grouped split carved from development
        idx = np.arange(len(dev))
        inner_train, inner_val = inner_validation_split(dev, idx, seed=seed)
        fit_kwargs = {}
        if len(inner_val):
            X_train, y_train = _slice(dev_graphs, inner_train), dev.y[inner_train]
            fit_kwargs['val_data'] = (_slice(dev_graphs, inner_val),
                                      dev.y[inner_val])
        else:
            X_train, y_train = dev_graphs, dev.y
        model.fit(X_train, y_train, **fit_kwargs)
        proba = model.predict_proba(test_graphs)
    else:
        X_train = extractor.transform(dev.sequences)
        X_test = extractor.transform(test.sequences)
        model = get_model(model_name, seed=seed, **params)
        model.fit(X_train, dev.y)
        proba = model.predict_proba(X_test)

    masks = test.subset_masks()
    scores = {}
    for tag, mask in masks.items():
        s = M.score(test.y[mask], proba[mask])
        lo, hi = M.bootstrap_ci(test.y, proba, mask, seed=seed)
        s['auprc_ci'] = [lo, hi]
        scores[tag] = s

    return {
        'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'model': model_name, 'features': features if uses_features else None,
        'node_features': (node_features if uses_graphs and cls.uses_graph_inputs
                          else None),
        'seed': seed,
        'holdout_fingerprint': H.load().fingerprint,
        'test_families': list(H.load().test_families),
        'n_dev': len(dev), 'n_test': len(test),
        'scores': scores,
        'proba': proba.tolist(), 'y': test.y.tolist(),
        'manifest': environment_manifest(),
    }


def print_scores(record: dict) -> None:
    print(f"\n=== HELD-OUT: {record['model']}"
          f"/{record['features'] or record['node_features'] or 'graphs'} === "
          f"trained on {record['n_dev']}, tested on {record['n_test']} peptides "
          f"from {len(record['test_families'])} families")
    print(f"{'subset':<14}{'n':>5}{'pos':>5}{'AUPRC':>8}{'95% CI':>18}"
          f"{'floor':>8}{'AUROC':>8}")
    print('-' * 66)
    for tag in SUBSETS:
        s = record['scores'][tag]
        lo, hi = s['auprc_ci']
        ci = f'[{lo:.3f}, {hi:.3f}]' if np.isfinite(lo) else '        --'
        print(f"{tag:<14}{s['n']:>5}{s['n_pos']:>5}{s['auprc']:>8.3f}"
              f"{ci:>18}{s['floor']:>8.3f}{s['auroc']:>8.3f}")


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='rf', help=f'one of {sorted(REGISTRY)}')
    p.add_argument('--features', default='dpc')
    p.add_argument('--node-features', default='descriptors')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--confirm', action='store_true',
                   help='required: acknowledges that this consumes the holdout')
    p.add_argument('--log', action='store_true',
                   help='list previous holdout evaluations and exit')
    args = p.parse_args()

    if not H.exists():
        print('No holdout split exists. Create it: python scripts/make_holdout.py')
        return 1

    log = _read_log()
    if args.log:
        if not log:
            print('No holdout evaluations recorded yet.')
            return 0
        print(f'{len(log)} previous holdout evaluation(s):\n')
        for r in log:
            s = r['scores']['scramble']
            print(f"  {r['timestamp']}  {r['model']}/"
                  f"{r['features'] or r['node_features']}"
                  f"  scramble AUPRC {s['auprc']:.3f}")
        return 0

    signature = (args.model, args.features, args.node_features)
    prior = [r for r in log
             if (r['model'], r['features'], r['node_features']) == signature]
    if prior:
        print(f'!! {args.model} has already been evaluated on the holdout '
              f'{len(prior)} time(s); the first result is the one to report.')

    if not args.confirm:
        print(f'Would evaluate {args.model} / features={args.features} / '
              f'node_features={args.node_features} on the held-out split '
              f'({len(prior)} prior evaluation(s)).\nRe-run with --confirm once '
              'model selection is finished.')
        return 1

    record = evaluate(args.model, args.features, args.node_features, args.seed)
    print_scores(record)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(LOG_PATH, 'a') as fh:
        fh.write(json.dumps(record) + '\n')
    print(f'appended to {LOG_PATH}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
