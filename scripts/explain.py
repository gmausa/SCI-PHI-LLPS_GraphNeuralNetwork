#!/usr/bin/env python
"""
Explainability, on the development split only.

1. Pair divergence: |p(positive) - p(scramble)| over composition-identical
   pairs, from the saved out-of-fold predictions, also divided by the sd of
   each model's predictions.
2. TreeSHAP on rf/dpc: which dipeptides carry the prediction.
3. Occlusion and composition dependence on the graph models.

TreeSHAP and occlusion fit on all development peptides, once per seed. Read
occlusion across seeds: its means move between refits.

``--out DIR`` also writes each analysis as CSV (header row, full precision,
empty cells where undefined), after checking it against the values the paper
prints; a file that fails is not written unless ``--allow-failed`` is given:

``order_sensitivity.csv``  config, seed, n_pairs, median_abs_dp, frac_identical, pred_sd
``shap.csv``               config, seed, rank, feature, mean_abs_shap
``occlusion.csv``          config, seed, positive, scramble, residue_types, correlation

Usage:
    python scripts/explain.py                     # all three, print tables
    python scripts/explain.py --skip-occlusion    # the two fast ones
    python scripts/explain.py --out DIR             # also write the CSV files
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.data.loading import load_dataset                       # noqa: E402
from llps.explain import (composition_dependence, composition_pairs,  # noqa: E402
                          occlusion_profile, pair_divergence,
                          treeshap_importance)

#: Setups the paper names as order-blind: each must tie every pair.
ORDER_BLIND = {
    'constant predictor': lambda name: name.startswith('prior/'),
    'G+R+K fraction': lambda name: name.startswith('grk/'),
    'composition-only forests': lambda name: name in ('rf/aac', 'extratrees/aac'),
    'graph models without edges': lambda name: name.endswith('/edges-none'),
}

#: Design controls, exempt from the "rf/dpc is the most order-sensitive" check.
DESIGN_CONTROL_MODELS = {'mlp', 'hybrid'}
DESIGN_CONTROL_INPUTS = {'patpairs', 'dpc-patpairs', 'wl'}

#: TreeSHAP on rf/dpc, the twelve largest five-seed means, as the paper prints them.
SHAP_TOP = (('KK', 0.1041), ('GG', 0.0447), ('RG', 0.0299), ('RR', 0.0262),
            ('GR', 0.0260), ('HG', 0.0191), ('GL', 0.0141), ('LY', 0.0127),
            ('HY', 0.0120), ('GH', 0.0096), ('GT', 0.0084), ('VG', 0.0070))

#: Occlusion: lowest and highest per-seed mean correlation, to one decimal.
OCCLUSION = {'gine/onehot': (0.6, 0.8), 'rgcn/onehot': (-0.3, 0.8)}


def candidate_name(record: dict) -> str:
    parts = [record['model']]
    if record.get('features'):
        parts.append(record['features'])
    config = record.get('config') or {}
    if config.get('node_features'):
        parts.append(config['node_features'])
    if (config.get('edge_mode') or 'real') != 'real':
        parts.append(f"edges-{config['edge_mode']}")
        if config.get('rewire_seed') is not None:
            parts.append(f"rw{config['rewire_seed']}")
    return '/'.join(parts)


def is_design_control(name: str) -> bool:
    parts = name.split('/')
    return (parts[0] in DESIGN_CONTROL_MODELS
            or bool(DESIGN_CONTROL_INPUTS & set(parts[1:])))


def load_oof(results_dir: str, y=None) -> dict[str, dict[int, list]]:
    """candidate -> seed -> out-of-fold probabilities, LOSO runs only.

    With ``y``, runs whose labels differ from it are dropped: their rows would
    not line up with the current split's pairs.
    """
    out: dict[str, dict[int, list]] = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(results_dir, '*.json'))):
        if path.endswith('_permutation.json'):
            continue
        try:
            with open(path) as fh:
                record = json.load(fh)
        except (json.JSONDecodeError, OSError):
            continue
        if not {'oof_proba', 'fold_of_row'} <= record.keys():
            continue
        if (record.get('config') or {}).get('shuffle_labels'):
            continue
        if record.get('protocol') != 'loso':
            continue
        if y is not None and record.get('y') != list(y):
            continue
        out[candidate_name(record)][record['seed']] = record['oof_proba']
    return out


def shap_summary(rows: list[dict]) -> dict[str, tuple[float, list[int]]]:
    """feature -> (mean |SHAP| over seeds, its rank at each seed), by mean."""
    values, ranks = defaultdict(list), defaultdict(list)
    for r in rows:
        values[r['feature']].append(r['mean_abs_shap'])
        ranks[r['feature']].append(r['rank'])
    means = {f: float(np.mean(v)) for f, v in values.items()}
    return {f: (means[f], ranks[f]) for f in sorted(means, key=lambda f: -means[f])}


# ------------------------------------------------- export and its checks
def _value(label: str, got: float, want: float, digits: int = 3):
    """A value is matched when the computed one rounds to it."""
    ok = bool(np.isfinite(got)) and abs(got - want) <= 0.5 * 10 ** -digits + 1e-12
    return ok, f'{label}: {got:.6f} (expected {want:.{digits}f})'


def _scaled(row: dict) -> float:
    return row['median_abs_dp'] / row['pred_sd'] if row['pred_sd'] > 0 else np.nan


def check_order(rows: list[dict]) -> list:
    by = defaultdict(list)
    for r in rows:
        by[r['config']].append(r)
    raw = {c: float(np.mean([r['median_abs_dp'] for r in rs])) for c, rs in by.items()}
    scaled = {c: float(np.mean([_scaled(r) for r in rs])) for c, rs in by.items()}
    checks = [(all(r['n_pairs'] == 54 for r in rows),
               'every candidate scored on 54 pairs')]
    for cfg, want in (('rf/dpc', 0.140), ('rgcn/onehot', 0.070),
                      ('gine/onehot', 0.084),
                      ('rgcn/onehot/edges-backbone-only', 0.013),
                      ('gine/onehot/edges-backbone-only', 0.007)):
        checks.append(_value(f'{cfg} median |dp|', raw.get(cfg, np.nan), want))
    for label, member in ORDER_BLIND.items():
        names = sorted(c for c in by if member(c))
        tied = all(r['frac_identical'] == 1.0 for c in names for r in by[c])
        checks.append((bool(names) and tied,
                       f'{label}: every pair tied at every seed '
                       f'({", ".join(names) or "none found"})'))
    for scale, values in (('raw', raw), ('divided by sd', scaled)):
        above = sorted((c for c, v in values.items() if v > values['rf/dpc']),
                       key=lambda c: -values[c])
        detail = (f'above it, design controls not yet in the paper: '
                  + ', '.join(f'{c} {values[c]:.3f}' for c in above)
                  if above else f'largest of all {len(values)}')
        checks.append((all(is_design_control(c) for c in above),
                       f'rf/dpc the largest reported setup, {scale}; {detail}'))
    for model in ('rgcn/onehot', 'gine/onehot'):
        ablated = f'{model}/edges-backbone-only'
        for scale, values in (('raw', raw), ('divided by sd', scaled)):
            drop = 1 - values[ablated] / values[model]
            checks.append((drop >= 0.75, f'{model} without patterning edges, '
                           f'{scale}: {drop:.1%} lower (at least 75%)'))
    return checks


def check_shap(rows: list[dict]) -> list:
    summary = shap_summary(rows)
    order = list(summary)
    seeds = sorted({r['seed'] for r in rows})
    checks = [(order[:5] == ['KK', 'GG', 'RG', 'RR', 'GR'],
               f'first five by the mean over seeds, as the paper names them: '
               f'{" ".join(order[:5])}')]
    leaders = [{r['feature'] for r in rows if r['seed'] == s and r['rank'] <= 5}
               for s in seeds]
    checks.append((all(t == set(order[:5]) for t in leaders),
                   f'the same five lead at each of the {len(seeds)} seeds'))
    for rank, (feature, value) in enumerate(SHAP_TOP, 1):
        got = order[rank - 1]
        ok, msg = _value(f'rank {rank} {got}', summary[got][0], value, 4)
        checks.append((ok and got == feature, f'{msg}, expected {feature}'))
    return checks


def check_occlusion(rows: list[dict]) -> list:
    checks = []
    for cfg, (lo, hi) in OCCLUSION.items():
        by_seed = defaultdict(list)
        for r in rows:
            if r['config'] == cfg:
                by_seed[r['seed']].append(r['correlation'])
        means = []
        for seed, values in sorted(by_seed.items()):
            c = np.array(values, dtype=float)
            c = c[np.isfinite(c)]
            checks.append((len(values) == 54 and len(c) == 31,
                           f'{cfg} seed {seed}: {len(c)} of {len(values)} pairs '
                           'defined (expected 31 of 54)'))
            means.append(float(c.mean()) if len(c) else np.nan)
        checks.append(_value(f'{cfg} lowest per-seed mean', min(means), lo, 1))
        checks.append(_value(f'{cfg} highest per-seed mean', max(means), hi, 1))
    return checks


def _cell(v) -> str:
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return ''
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def export(out_dir: str, files: dict, allow_failed: bool,
           verbose: bool = False) -> bool:
    """files: name -> (columns, rows, checks). True if every file was written."""
    written = True
    for name, (columns, rows, checks) in files.items():
        n_fail = sum(not ok for ok, _ in checks)
        print(f'{name}: {len(checks) - n_fail}/{len(checks)} checks pass')
        for ok, msg in checks:
            if verbose or not ok:
                print(f'  [{"PASS" if ok else "FAIL"}] {msg}')
        if n_fail and not allow_failed:
            written = False
            print('  -> NOT WRITTEN (checks failed)')
            continue
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, name)
        with open(path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(columns)
            for r in rows:
                w.writerow([_cell(r.get(c)) for c in columns])
        print(f'  -> written: {path} ({len(rows)} rows)')
    return written


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results-dir', default='results')
    p.add_argument('--skip-occlusion', action='store_true',
                   help='skip the graph-model occlusion pass (the slow one)')
    p.add_argument('--occlusion-pairs', type=int, default=0,
                   help='how many composition-identical pairs to profile '
                        '(0 = all)')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                   help='seeds of the TreeSHAP and occlusion fits')
    p.add_argument('--out', metavar='DIR',
                   help='also write each analysis in full as CSV to DIR')
    p.add_argument('--allow-failed', action='store_true',
                   help='with --out, write files whose checks fail (after review)')
    p.add_argument('--verbose', action='store_true',
                   help='with --out, list passing checks too')
    args = p.parse_args()

    data = load_dataset(split='dev')
    pairs = composition_pairs(data)
    print(f'development split: {len(data)} peptides, '
          f'{len(pairs)} composition-identical pairs')

    # ------------------------------------------------ 1. pair divergence
    print('\n=== 1. ORDER SENSITIVITY: |p(positive) - p(scramble)| over '
          'composition-identical pairs ===')
    print('/sd: divided by the sd of the out-of-fold predictions')
    oof = load_oof(args.results_dir, data.y.tolist())
    print(f'{"candidate":<36}{"median |dp|":>13}{"/sd":>8}{"identical":>11}'
          f'{"seeds":>7}')
    print('-' * 75)
    order_rows, summary = [], []
    for name, by_seed in oof.items():
        mine = []
        for seed, proba in sorted(by_seed.items()):
            proba = np.asarray(proba, dtype=float)
            s = pair_divergence(proba, pairs)
            if not np.isfinite(s['median']):
                continue
            mine.append({'config': name, 'seed': seed, 'n_pairs': s['n_pairs'],
                         'median_abs_dp': s['median'],
                         'frac_identical': s['frac_identical'],
                         'pred_sd': float(np.std(proba, ddof=1))})
        if not mine:
            continue
        order_rows.extend(mine)
        summary.append((name,
                        float(np.mean([r['median_abs_dp'] for r in mine])),
                        float(np.mean([_scaled(r) for r in mine])),
                        float(np.mean([r['frac_identical'] for r in mine])),
                        len(mine)))
    for name, median, scaled, frac, n in sorted(summary, key=lambda r: -r[1]):
        print(f'{name:<36}{median:>13.4f}{scaled:>8.3f}{frac:>10.1%}{n:>7}')

    # ------------------------------------------------------- 2. TreeSHAP
    print(f'\n=== 2. TreeSHAP on rf/dpc: mean |SHAP| over seeds '
          f'{" ".join(map(str, args.seeds))}, and the rank at each ===')
    shap_rows = []
    for seed in args.seeds:
        ranked = treeshap_importance(data, 'rf', 'dpc', seed=seed, top_k=None)
        shap_rows += [{'config': 'rf/dpc', 'seed': seed, 'rank': rank,
                       'feature': name.removeprefix('dpc_'),
                       'mean_abs_shap': value}
                      for rank, (name, value) in enumerate(ranked, 1)]
    for name, (value, ranks) in list(shap_summary(shap_rows).items())[:15]:
        print(f'   {name:<6}{value:.4f}   ranks {" ".join(map(str, ranks))}')

    # ------------------------------------------- 3. occlusion on graphs
    occlusion_rows = []
    if args.skip_occlusion:
        print('\n[skipped] graph occlusion')
    else:
        print('\n=== 3. OCCLUSION: correlation of per-residue-type effects '
              'across a pair (~1 = identity alone) ===')

        from llps.data.graphs import build_graphs
        from llps.models.base import get_model

        subset = pairs[:args.occlusion_pairs] if args.occlusion_pairs else pairs
        usable = sum(1 for a, _ in subset if len(set(data.sequences[a])) >= 3)
        print(f'  {len(subset)} pairs, {usable} with the three residue types a '
              'correlation needs')
        for model_name, node_features in (('rgcn', 'onehot'), ('gine', 'onehot')):
            config = f'{model_name}/{node_features}'
            means = []
            for seed in args.seeds:
                graphs = build_graphs(data, node_features=node_features)
                est = get_model(model_name, seed=seed)
                est.fit(graphs, data.y)
                scores = []
                for pos_i, scr_i in subset:
                    ap = occlusion_profile(est, graphs, pos_i)
                    bp = occlusion_profile(est, graphs, scr_i)
                    c = composition_dependence(data.sequences[pos_i], ap,
                                               data.sequences[scr_i], bp)
                    occlusion_rows.append({
                        'config': config, 'seed': seed,
                        'positive': data.sequences[pos_i],
                        'scramble': data.sequences[scr_i],
                        'residue_types': len(set(data.sequences[pos_i])),
                        'correlation': c})
                    if np.isfinite(c):
                        scores.append(c)
                if scores:
                    arr = np.asarray(scores)
                    means.append(arr.mean())
                    print(f'  {config:<14} seed {seed}  composition dependence = '
                          f'{arr.mean():+.3f} (sd {arr.std():.3f}, median '
                          f'{np.median(arr):+.3f}, n={len(arr)})', flush=True)
            if means:
                print(f'  {config:<14} per-seed means {min(means):+.3f} to '
                      f'{max(means):+.3f}')

    if not args.out:
        return 0
    print(f'\n=== EXPORT to {args.out} ===')
    files = {
        'order_sensitivity.csv': (
            ['config', 'seed', 'n_pairs', 'median_abs_dp', 'frac_identical',
             'pred_sd'], order_rows, check_order(order_rows)),
        'shap.csv': (['config', 'seed', 'rank', 'feature', 'mean_abs_shap'],
                     shap_rows, check_shap(shap_rows)),
    }
    if occlusion_rows:
        files['occlusion.csv'] = (
            ['config', 'seed', 'positive', 'scramble', 'residue_types',
             'correlation'], occlusion_rows, check_occlusion(occlusion_rows))
    return 0 if export(args.out, files, args.allow_failed, args.verbose) else 1


if __name__ == '__main__':
    sys.exit(main())
