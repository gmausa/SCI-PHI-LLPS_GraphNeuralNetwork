#!/usr/bin/env python
"""
Run models on the shared evaluation protocol and save each run to results/.

Examples
--------
    python scripts/run_experiment.py --models rf svm logreg --features aac dpc patterning all
    python scripts/run_experiment.py --models rf gatv2 gine --features dpc   # graph models ignore --features
    python scripts/run_experiment.py --models rf --features dpc --permutation-test
    python scripts/run_experiment.py --models rf --features dpc --per-fold
    python scripts/run_experiment.py --models rf svm gbm --features dpc --compare-to rf
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.data.features import REGISTRY as FEATURE_REGISTRY  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402
from llps.data.node_features import REGISTRY as NODE_FEATURE_REGISTRY  # noqa: E402
from llps.evaluation import metrics as M  # noqa: E402
from llps.evaluation.protocol import permutation_test, run_experiment  # noqa: E402
from llps.evaluation.reporting import (comparison_table,  # noqa: E402
                                       per_fold_table, permutation_table,
                                       save_permutation, save_result,
                                       summary_table)
from llps.models import available_models  # noqa: E402
from llps.progress import advance, set_suffix, task  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', nargs='+', default=['rf', 'svm'],
                   help=f'available: {", ".join(available_models())}')
    p.add_argument('--features', nargs='+', default=['aac', 'dpc'],
                   help=f'available: {", ".join(sorted(FEATURE_REGISTRY))} '
                        '(ignored by pure graph models; used by hybrid)')
    p.add_argument('--node-features', nargs='+', default=['descriptors'],
                   help=f'residue representation for graph models: '
                        f'{", ".join(sorted(NODE_FEATURE_REGISTRY))} '
                        '(ignored by feature-only models)')
    p.add_argument('--global-node', action='store_true',
                   help='add a virtual node adjacent to every residue, giving '
                        'each layer a whole-chain channel (graph models only)')
    p.add_argument('--positional', action='store_true',
                   help='add chain position (fractional + terminus proximity) '
                        'to the node encoder (graph models only)')
    p.add_argument('--edge-mode', default='real',
                   choices=['real', 'backbone-only', 'random',
                            'random-by-length', 'none'],
                   help='structural ablation (graph models only): keep the '
                        'graph, drop patterning edges, rewire at random, '
                        'rewire identically within a length class, or remove '
                        'every edge')
    p.add_argument('--rewire-seed', type=int, default=None,
                   help='which random graph to draw; vary it across runs to '
                        'get a null band instead of one arbitrary topology')
    p.add_argument('--polar-class', action='store_true',
                   help='let N/Q/S/T form patterning contacts; aliphatics stay '
                        'unclassed (graph models only)')
    p.add_argument('--protocol', choices=['loso', 'group_kfold'], default='loso')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--per-fold', action='store_true',
                   help='print the per-fold breakdown for each run')
    p.add_argument('--permutation-test', action='store_true',
                   help='negative control: re-run on shuffled labels')
    p.add_argument('--n-permutations', type=int, default=20)
    p.add_argument('--shuffle-within', default='scramble',
                   choices=['full', 'scramble', 'independent'],
                   help='subset whose per-fold prevalence the permutation '
                        'control preserves; only that subset is interpretable')
    p.add_argument('--compare-to', metavar='MODEL',
                   help='paired bootstrap of every run against this model')
    p.add_argument('--subset', default='scramble',
                   choices=['full', 'scramble', 'independent'],
                   help='subset used for per-fold output and comparisons')
    p.add_argument('--metric', default='auprc_norm',
                   choices=['auprc_norm', 'auprc', 'auroc'],
                   help='statistic for --compare-to (default: floor-corrected '
                        'AUPRC, the only one comparable across folds)')
    p.add_argument('--no-save', action='store_true')
    p.add_argument('--no-progress', action='store_true',
                   help='silence progress reporting (same as LLPS_PROGRESS=0)')
    args = p.parse_args()

    if args.no_progress:
        os.environ['LLPS_PROGRESS'] = '0'

    data = load_dataset()
    print(data.describe())

    from llps.models.base import REGISTRY

    # planned up front, so progress can show n of N
    planned: list[tuple] = []
    skipped: dict[tuple, str] = {}
    for model in args.models:
        cls = REGISTRY[model]
        feature_sets = ([None] if cls.representation == 'graphs'
                        else args.features)
        node_sets = (args.node_features
                     if cls.representation in ('graphs', 'hybrid') else [None])
        for feats in feature_sets:
            if not cls.accepts_features(feats):
                skipped[(model, feats, None)] = (
                    f'needs one of {cls.compatible_features}')
                continue
            for nf in node_sets:
                if not cls.accepts_node_features(nf):
                    skipped[(model, feats, nf)] = (
                        "no embedding layer for node_features='learned'")
                    continue
                planned.append((model, feats, nf))
    print(f'{args.protocol}, seed {args.seed}: {len(planned)} run(s)'
          + (f', {len(skipped)} skipped' if skipped else ''))
    for (model, feats, nf), why in skipped.items():
        print(f'  skip {model}/{feats or nf}: {why}')

    results, saved = {}, []
    with task('sweep', total=len(planned)) as sweep:
        for model, feats, nf in planned:
            variants = ([] if args.edge_mode == 'real'
                        else [f'edges-{args.edge_mode}'])
            if args.rewire_seed is not None and args.edge_mode.startswith('random'):
                variants.append(f'rw{args.rewire_seed}')
            variants += [t for t, on in (('polar', args.polar_class),
                                        ('global', args.global_node),
                                        ('pos', args.positional)) if on]
            tag = '/'.join(filter(None, [feats, nf, *variants]))
            set_suffix(sweep, f'{model}/{tag or "graphs"}')
            r = run_experiment(data, model=model, features=feats,
                               protocol=args.protocol, seed=args.seed,
                               node_features=nf or 'descriptors',
                               global_node=args.global_node,
                               positional=args.positional,
                               polar_class=args.polar_class,
                               edge_mode=args.edge_mode,
                               rewire_seed=args.rewire_seed)
            results[(model, tag or 'graphs')] = r
            advance(sweep)
            if not args.no_save:
                saved.append(save_result(r))

    print()
    print(summary_table(results))

    if args.per_fold:
        for r in results.values():
            print()
            print(per_fold_table(r, args.subset))

    if args.compare_to:
        # 'rf' or 'gine/dpc/meiler'; a bare model name must match one run only
        matches = [k for k in results
                   if k[0] == args.compare_to
                   or f'{k[0]}/{k[1]}' == args.compare_to]
        if not matches:
            print(f'\n[skip] --compare-to {args.compare_to!r} is not among the '
                  f'runs: {", ".join(f"{m}/{t}" for m, t in results)}')
        elif len(matches) > 1:
            print(f'\n[skip] --compare-to {args.compare_to!r} matches '
                  f'{len(matches)} runs, name one: '
                  f'{", ".join(f"{m}/{t}" for m, t in matches)}')
        else:
            ref_key = matches[0]
            ref = results[ref_key]
            ref_label = f'{ref_key[0]}/{ref_key[1]}'
            masks = data.subset_masks()
            comparisons = []
            for (model, tag), r in results.items():
                if (model, tag) == ref_key:
                    continue
                c = M.paired_bootstrap_test(
                    ref.y, r.oof_proba, ref.oof_proba, masks[args.subset],
                    ref.fold_of_row, seed=args.seed, metric=args.metric)
                c.update(label=f'{model}/{tag} vs {ref_label}',
                         subset=args.subset)
                comparisons.append(c)
            if comparisons:
                print()
                print(comparison_table(comparisons, ref_label))

    if args.permutation_test:
        for model in args.models:
            cls = REGISTRY[model]
            feats = (None if cls.representation == 'graphs'
                     else args.features[0])
            node_sets = (args.node_features
                         if cls.representation in ('graphs', 'hybrid')
                         else [None])
            for nf in node_sets:
                if not cls.accepts_node_features(nf):
                    continue
                # every graph option must reach the control as well
                variants = ([] if args.edge_mode == 'real'
                            else [f'edges-{args.edge_mode}'])
                if (args.rewire_seed is not None
                        and args.edge_mode.startswith('random')):
                    variants.append(f'rw{args.rewire_seed}')
                variants += [t for t, on in (('polar', args.polar_class),
                                             ('global', args.global_node),
                                             ('pos', args.positional)) if on]
                tag = '/'.join(filter(None, [feats, nf, *variants]))
                print(f'\n--- {model}/{tag or "graphs"} '
                      f'({args.n_permutations} permutations) ---')
                perm = permutation_test(data, model=model, features=feats,
                                        protocol=args.protocol,
                                        n_permutations=args.n_permutations,
                                        seed=args.seed,
                                        node_features=nf or 'descriptors',
                                        global_node=args.global_node,
                                        positional=args.positional,
                                        polar_class=args.polar_class,
                                        edge_mode=args.edge_mode,
                                        rewire_seed=args.rewire_seed,
                                        shuffle_within=args.shuffle_within)
                print(permutation_table(perm))
                if not args.no_save:
                    print(f'written to {save_permutation(perm)}')

    if saved:
        print(f'\n{len(saved)} result file(s) written to results/')
    return 0


if __name__ == '__main__':
    sys.exit(main())
