#!/usr/bin/env python
"""
Export the manuscript's figure source data: ``chance.csv``, ``development.csv``,
``holdout.csv`` and ``ablation.csv``.

Every value is recomputed from saved runs and predictions; nothing is fitted.
Each file is checked against the values the paper prints, and a file that fails
goes to ``results/figure_export_failed/`` instead, unless ``--allow-failed``.

Sources:
- development and ablation: the saved LOSO runs in ``results/*.json``, resolved
  as ``compare_runs.py`` resolves them.
- held-out RF/dipeptides, RGCN/identity and GIN/identity: seed 0 from
  ``results/holdout_log.jsonl``, seeds 1-4 from
  ``results/holdout_posthoc_seed_sensitivity/``.
- held-out RGCN and GIN with ESM-2 and Meiler: ``results/holdout_graph_inputs/``.
- chance: ``metrics.chance_level``, 20 000 draws, seed 0.

Usage:
    python scripts/export_figure_data.py                      # all four files
    python scripts/export_figure_data.py --files chance holdout
    python scripts/export_figure_data.py --allow-failed       # export despite failed checks
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from multiprocessing import get_context

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'scripts'))
# The bootstrap runs across processes; keep each one single-threaded.
os.environ.setdefault('OMP_NUM_THREADS', '1')

from llps.config import RESULTS_DIR                                  # noqa: E402
from llps.data.loading import load_dataset                           # noqa: E402

OUT_DIR = os.path.join(REPO, 'manuscript', 'figures', 'data')
FAILED_DIR = os.path.join(RESULTS_DIR, 'figure_export_failed')
POSTHOC_DIR = os.path.join(RESULTS_DIR, 'holdout_posthoc_seed_sensitivity')
GRAPH_INPUTS_DIR = os.path.join(RESULTS_DIR, 'holdout_graph_inputs')
HOLDOUT_LOG = os.path.join(RESULTS_DIR, 'holdout_log.jsonl')
MANIFEST = os.path.join(REPO, 'data', 'holdout_manifest.json')

SEEDS = (0, 1, 2, 3, 4)
REFERENCE = 'rf/dpc'
N_CHANCE_DRAWS = 20_000
CHANCE_SEED = 0
N_BOOT = 2000
#: A printed three-decimal value is matched when the computed one rounds to it.
TOL = 0.0005 + 1e-12

# ---------------------------------------------------------------- labels
MODEL_LABEL = {
    'prior': 'constant', 'grk': 'GRK', 'rf': 'RF', 'extratrees': 'ET',
    'svm': 'SVM', 'logreg': 'LR', 'gbm': 'GBM', 'knn': 'kNN', 'gnb': 'NB',
    'gat': 'GAT', 'gatv2': 'GATv2', 'gine': 'GIN', 'rgcn': 'RGCN', 'cnn': 'CNN',
}
INPUT_LABEL = {
    'aac': 'composition', 'dpc': 'dipeptides', 'patterning': 'patterning',
    'descriptors': 'properties', 'expasy7': 'expasy7', 'expasy': 'expasy19',
    'meiler': 'meiler', 'onehot': 'identity', 'learned': 'learned',
    'esm2': 'esm2',
}
GROUP = {'prior': 'baseline', 'grk': 'baseline', 'cnn': 'convolutional',
         'gat': 'graph', 'gatv2': 'graph', 'gine': 'graph', 'rgcn': 'graph'}
#: One config per baseline. The others are the same baseline run with an
#: unused feature set (``prior`` ignores its input entirely; see the report).
BASELINES = {'prior/aac': 'constant', 'grk/aac': 'G+R+K'}
BASELINE_ALIASES = {'prior/dpc', 'prior/patterning', 'prior/all', 'grk/all'}
NEGATIVE_SUBSET = {'scrambles': 'scramble', 'independent': 'independent'}

EDGE_LABEL = {'real': 'full', 'edges-backbone-only': 'backbone',
              'edges-random': 'random_sequence',
              'edges-random-by-length': 'random_length', 'edges-none': 'none'}


# ------------------------------------------------------------ utilities
def fmt(v) -> str:
    if v is None:
        return ''
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def write_csv(path: str, columns: list[str], rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in columns])


class Checks:
    """Values the paper prints, compared at the precision it prints them."""

    def __init__(self, name: str):
        self.name, self.items = name, []

    def value(self, label: str, got: float, want: float) -> None:
        ok = bool(np.isfinite(got)) and abs(got - want) <= TOL
        self.items.append((ok, f'{label}: {got:.6f} (paper {want:.3f})'))

    def true(self, label: str, ok: bool, detail: str = '') -> None:
        self.items.append((bool(ok), f'{label}{": " + detail if detail else ""}'))

    @property
    def passed(self) -> bool:
        return all(ok for ok, _ in self.items)

    def report(self, verbose: bool = False) -> str:
        n_fail = sum(not ok for ok, _ in self.items)
        lines = [f'{self.name}: {len(self.items) - n_fail}/{len(self.items)} '
                 'checks pass']
        lines += [f'  [{"PASS" if ok else "FAIL"}] {msg}'
                  for ok, msg in self.items if verbose or not ok]
        return '\n'.join(lines)


def per_fold_mean(record: dict, subset: str) -> float:
    vals = [f.get('auprc_norm') for f in record['per_fold'][subset]]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float('nan')


def load_runs() -> dict[str, dict[int, dict]]:
    """candidate -> seed -> record, resolved exactly as compare_runs.py does."""
    from compare_runs import candidate_name, load_records
    y = load_dataset(split='dev').y.tolist()
    runs: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in load_records(RESULTS_DIR, None, 'loso'):
        if r['y'] == y:
            runs[candidate_name(r)][r['seed']] = r       # later path wins
    return runs


# --------------------------------------------------------------- chance
def build_chance():
    from llps.data.splits import make_folds
    from llps.evaluation import metrics as M
    dev, test = load_dataset(split='dev'), load_dataset(split='test')
    # seed-0 folds: the independent negatives' folds change with the seed
    dev_folds = np.full(len(dev), -1)
    for i, (_, test_idx) in enumerate(make_folds(dev, protocol='loso', seed=0)):
        dev_folds[test_idx] = i
    test_folds = np.zeros(len(test), dtype=int)
    rows = []
    for split, data, folds in (('development', dev, dev_folds),
                               ('test', test, test_folds)):
        masks = data.subset_masks()
        for negative, subset in NEGATIVE_SUBSET.items():
            c = M.chance_level(data.y, folds, masks[subset], 'auprc_norm',
                               n_draws=N_CHANCE_DRAWS, seed=CHANCE_SEED)
            rows.append({'split': split, 'negative': negative,
                         'mean': c['mean'], 'sd': c['sd'], 'p95': c['p95']})
    ck = Checks('chance.csv')
    expected = {('development', 'scrambles'): (0.266, 0.126, 0.479),
                ('development', 'independent'): (0.176, 0.076, 0.310),
                ('test', 'scrambles'): (0.092, 0.138, 0.350),
                ('test', 'independent'): (0.082, 0.119, 0.306)}
    for r in rows:
        for key, want in zip(('mean', 'sd', 'p95'), expected[(r['split'], r['negative'])]):
            ck.value(f"{r['split']}/{r['negative']} {key}", r[key], want)
    return ['split', 'negative', 'mean', 'sd', 'p95'], rows, ck


# ---------------------------------------------------------- development
def _boot_job(task):
    name, seed, y, proba, ref_proba, folds = task
    from llps.evaluation import metrics as M
    mask = load_dataset(split='dev').subset_masks()['scramble']
    r = M.paired_bootstrap_test(np.asarray(y), np.asarray(proba),
                                np.asarray(ref_proba), mask, np.asarray(folds),
                                n_boot=N_BOOT, seed=seed, metric='auprc_norm')
    lo, hi = r['ci']
    return name, seed, not (lo <= 0 <= hi)


def development_setups(runs):
    """(config, setup, model, input, group) for every setup the spec covers."""
    chosen, excluded = [], []
    for cand in sorted(runs):
        parts = cand.split('/')
        if len(parts) != 2 or sorted(runs[cand]) != list(SEEDS):
            continue                      # ablation variants, partial seed sets
        model, feat = parts
        if cand in BASELINES:
            chosen.append((cand, BASELINES[cand], MODEL_LABEL[model], '', 'baseline'))
        elif cand in BASELINE_ALIASES:
            excluded.append((cand, 'duplicate config of a baseline already exported'))
        elif model in MODEL_LABEL and feat in INPUT_LABEL:
            group = GROUP.get(model, 'classical')
            chosen.append((cand, f'{MODEL_LABEL[model]}/{INPUT_LABEL[feat]}',
                           MODEL_LABEL[model], INPUT_LABEL[feat], group))
        else:
            excluded.append((cand, 'no model or input label in the spec'))
    return chosen, excluded


def build_development(runs, workers: int):
    chosen, excluded = development_setups(runs)
    ref = runs[REFERENCE]
    tasks = [(cfg, s, ref[s]['y'], runs[cfg][s]['oof_proba'], ref[s]['oof_proba'],
              ref[s]['fold_of_row'])
             for cfg, *_ in chosen if cfg != REFERENCE for s in SEEDS]
    print(f'  development: {len(chosen)} setups; {len(tasks)} paired bootstraps '
          f'({N_BOOT} resamples) on {workers} workers...', flush=True)
    resolved = defaultdict(dict)
    with get_context('spawn').Pool(workers) as pool:
        for name, seed, res in pool.imap_unordered(_boot_job, tasks, chunksize=1):
            resolved[name][seed] = res
    rows = []
    for cfg, setup, model, inp, group in chosen:
        ruled = (None if cfg == REFERENCE
                 else all(resolved[cfg][s] for s in SEEDS))
        for s in SEEDS:
            rows.append({'setup': setup, 'config': cfg, 'model': model,
                         'input': inp, 'group': group, 'seed': s,
                         'auprc_norm_scrambles': per_fold_mean(runs[cfg][s], 'scramble'),
                         'auprc_norm_independent': per_fold_mean(runs[cfg][s], 'independent'),
                         'ruled_out': ruled})

    def mean(setup, col):
        return float(np.mean([r[col] for r in rows if r['setup'] == setup]))
    ck = Checks('development.csv')
    for setup, scr, ind in (('RF/dipeptides', 0.629, 0.729),
                            ('ET/dipeptides', 0.627, 0.768),
                            ('RF/composition', -0.036, 0.921),
                            ('G+R+K', 0.070, 0.842),
                            ('RF/patterning', 0.252, 0.646),
                            ('ET/patterning', 0.355, 0.620)):
        ck.value(f'{setup} scrambles', mean(setup, 'auprc_norm_scrambles'), scr)
        ck.value(f'{setup} independent', mean(setup, 'auprc_norm_independent'), ind)
    ck.value('GIN/identity scrambles', mean('GIN/identity', 'auprc_norm_scrambles'), 0.606)
    ck.value('RGCN/identity scrambles', mean('RGCN/identity', 'auprc_norm_scrambles'), 0.377)
    neural = sorted({r['setup'] for r in rows if r['group'] in ('graph', 'convolutional')})
    best = max(neural, key=lambda s: mean(s, 'auprc_norm_scrambles'))
    ck.true('no graph/convolutional setup above RF/dipeptides on scrambles',
            mean(best, 'auprc_norm_scrambles') < mean('RF/dipeptides', 'auprc_norm_scrambles'),
            f'best is {best} at {mean(best, "auprc_norm_scrambles"):.6f}')
    ruled = sorted({r['setup'] for r in rows
                    if r['group'] in ('graph', 'convolutional') and r['ruled_out']})
    ck.true('five graph/convolutional setups ruled out', len(ruled) == 5,
            f'{len(ruled)}: {", ".join(ruled)}')
    cols = ['setup', 'config', 'model', 'input', 'group', 'seed',
            'auprc_norm_scrambles', 'auprc_norm_independent', 'ruled_out']
    return cols, rows, ck, excluded


# -------------------------------------------------------------- holdout
#: (model, input, label, config), in the order of Table 2 and Figure 2.
HOLDOUT_SETUPS = (('rf', 'dpc', 'RF/dipeptides', 'rf/dpc'),
                  ('rgcn', 'onehot', 'RGCN/identity', 'rgcn/onehot'),
                  ('rgcn', 'esm2', 'RGCN/ESM-2', 'rgcn/esm2'),
                  ('rgcn', 'meiler', 'RGCN/Meiler', 'rgcn/meiler'),
                  ('gine', 'onehot', 'GIN/identity', 'gine/onehot'),
                  ('gine', 'esm2', 'GIN/ESM-2', 'gine/esm2'),
                  ('gine', 'meiler', 'GIN/Meiler', 'gine/meiler'))
#: The setups whose seed 0 is in holdout_log.jsonl and seeds 1-4 in POSTHOC_DIR.
LOGGED = {'rf/dpc', 'rgcn/onehot', 'gine/onehot'}


def _holdout_records(test):
    fp = json.load(open(MANIFEST))['dataset_fingerprint']
    by = {}
    for line in open(HOLDOUT_LOG):
        r = json.loads(line)
        key = (r['model'], r.get('features') or r.get('node_features'), r['seed'])
        if key in by:
            raise SystemExit(f'held-out log holds {key} twice; refusing to pick one')
        by[key] = (r, 'holdout_log.jsonl (pre-registered)')
    for model, inp, _, cfg in HOLDOUT_SETUPS:
        for s in (SEEDS[1:] if cfg in LOGGED else SEEDS):
            path = (os.path.join(POSTHOC_DIR, f'{model}_seed{s}.json') if cfg in LOGGED
                    else os.path.join(GRAPH_INPUTS_DIR, f'{model}_{inp}_seed{s}.json'))
            rec = json.load(open(path))
            got = (rec['model'], rec.get('features') or rec.get('node_features'), rec['seed'])
            if got != (model, inp, s):
                raise SystemExit(f'{path} holds {got}')
            by[(model, inp, s)] = (rec, os.path.relpath(path, REPO))
    for key, (r, src) in by.items():
        if r['holdout_fingerprint'] != fp or r['y'] != test.y.tolist():
            raise SystemExit(f'{key} from {src} does not match the held-out split')
    return by


def build_holdout():
    from sklearn.metrics import average_precision_score
    from llps.evaluation import metrics as M
    test = load_dataset(split='test')
    masks = test.subset_masks()
    recs = _holdout_records(test)
    rows, sources = [], []
    for model, inp, setup, cfg in HOLDOUT_SETUPS:
        for s in SEEDS:
            rec, src = recs[(model, inp, s)]
            sources.append(f'{cfg} seed {s}: {src}')
            proba = np.asarray(rec['proba'], dtype=float)
            for negative, subset in NEGATIVE_SUBSET.items():
                mask = masks[subset]
                sc = M.score(test.y[mask], proba[mask])
                stored = rec['scores'][subset]
                for k in ('auprc', 'auprc_norm', 'auroc'):
                    if abs(sc[k] - stored[k]) > 1e-12:
                        raise SystemExit(f'{cfg} seed {s} {subset} {k}: re-scored '
                                         f'{sc[k]} != stored {stored[k]}')
                row = {'setup': setup, 'config': cfg, 'negative': negative,
                       'seed': s, 'auprc': sc['auprc'],
                       'auprc_norm': sc['auprc_norm'], 'auroc': sc['auroc']}
                # bootstrap_ci's own resamples, scored raw and floor-corrected
                yy, pp = test.y[mask], proba[mask]
                rng = np.random.default_rng(s)
                raw, norm = [], []
                for _ in range(N_BOOT):
                    idx = rng.integers(0, len(yy), len(yy))
                    ap = M._safe(average_precision_score, yy[idx], pp[idx])
                    if np.isfinite(ap):
                        floor = float(np.mean(yy[idx]))
                        raw.append(ap)
                        norm.append((ap - floor) / (1 - floor))
                row['ci_low'], row['ci_high'] = np.percentile(norm, [2.5, 97.5])
                row['auprc_ci_low'], row['auprc_ci_high'] = np.percentile(raw, [2.5, 97.5])
                ref = M.bootstrap_ci(test.y, proba, mask, n_boot=N_BOOT, seed=s)
                got = (row['auprc_ci_low'], row['auprc_ci_high'])
                if ref != got or not np.allclose(got, stored['auprc_ci'], atol=1e-12):
                    raise SystemExit(f'{cfg} seed {s} {subset}: resamples do not '
                                     'reproduce bootstrap_ci or the stored interval')
                rows.append(row)

    def per_seed(setup, negative, col='auprc_norm'):
        return np.array([next(r[col] for r in rows if r['setup'] == setup
                              and r['negative'] == negative and r['seed'] == s)
                         for s in SEEDS])
    # Table 2: five-seed means, and the lowest and highest seed against scrambles.
    ck = Checks('holdout.csv')
    for setup, scr, lo, hi, ind, ind_auc in (
            ('RF/dipeptides', 0.643, 0.590, 0.672, 0.618, 0.775),
            ('RGCN/identity', 0.279, 0.203, 0.382, 0.889, 0.928),
            ('RGCN/ESM-2', 0.254, -0.020, 0.575, 0.750, 0.885),
            ('RGCN/Meiler', 0.306, 0.173, 0.399, 0.889, 0.936),
            ('GIN/identity', 0.124, -0.007, 0.278, 0.699, 0.848),
            ('GIN/ESM-2', 0.347, 0.250, 0.522, 0.650, 0.812),
            ('GIN/Meiler', 0.358, -0.031, 0.630, 0.703, 0.860)):
        v = per_seed(setup, 'scrambles')
        ck.value(f'{setup} scrambles mean', v.mean(), scr)
        ck.value(f'{setup} scrambles lowest seed', v.min(), lo)
        ck.value(f'{setup} scrambles highest seed', v.max(), hi)
        ck.value(f'{setup} independent mean', per_seed(setup, 'independent').mean(), ind)
        ck.value(f'{setup} independent AUROC mean',
                 per_seed(setup, 'independent', 'auroc').mean(), ind_auc)
    # The text's claims about single seeds.
    rf_scr, rf_ind = per_seed('RF/dipeptides', 'scrambles'), per_seed('RF/dipeptides', 'independent')
    ck.true('RF/dipeptides above the 0.350 chance percentile at every seed',
            (rf_scr > 0.350).all())
    graph = [s for _, _, s, _ in HOLDOUT_SETUPS[1:]]
    ck.true('every graph setup below RF/dipeptides against scrambles at every seed',
            all((per_seed(g, 'scrambles') < rf_scr).all() for g in graph))
    ck.true('no graph setup above 0.350 at more than three seeds',
            all((per_seed(g, 'scrambles') > 0.350).sum() <= 3 for g in graph))
    below = {g: int((per_seed(g, 'independent') < rf_ind).sum()) for g in graph}
    ck.true('against independent negatives, each GIN setup below RF/dipeptides at two '
            'seeds, RGCN/ESM-2 at one, the other RGCN setups at none',
            below == {'RGCN/identity': 0, 'RGCN/ESM-2': 1, 'RGCN/Meiler': 0,
                      'GIN/identity': 2, 'GIN/ESM-2': 2, 'GIN/Meiler': 2}, str(below))
    cols = ['setup', 'config', 'negative', 'seed', 'auprc', 'auprc_norm', 'auroc',
            'ci_low', 'ci_high', 'auprc_ci_low', 'auprc_ci_high']
    return cols, rows, ck, sources


# ------------------------------------------------------------- ablation
def build_ablation(runs):
    rows = []
    variants = [('rgcn', 'expasy7'), ('rgcn', 'onehot'), ('gine', 'onehot')]
    for model, nf in variants:
        for cand in sorted(runs):
            parts = cand.split('/')
            if parts[:2] != [model, nf]:
                continue
            mode = parts[2] if len(parts) > 2 else 'real'
            if mode not in EDGE_LABEL or len(parts) > 4:
                continue
            if model == 'gine' and mode not in ('real', 'edges-backbone-only'):
                continue
            draw = None
            if mode == 'edges-random':
                # draw 0 is the default rewiring seed; rwK is --rewire-seed K
                draw = int(parts[3][2:]) if len(parts) == 4 else 0
            for s in sorted(runs[cand]):
                rows.append({'model': MODEL_LABEL[model], 'config': cand,
                             'node_features': INPUT_LABEL[nf],
                             'edges': EDGE_LABEL[mode], 'draw': draw, 'seed': s,
                             'auprc_norm': per_fold_mean(runs[cand][s], 'scramble')})

    def m(model, nf, edges, draw=None, seeds=None):
        v = [r['auprc_norm'] for r in rows if r['model'] == model
             and r['node_features'] == nf and r['edges'] == edges
             and (draw is None or r['draw'] == draw)
             and (seeds is None or r['seed'] in seeds)]
        return float(np.mean(v)) if v else float('nan')
    ck = Checks('ablation.csv')
    for edges, a, b in (('full', 0.483, 0.377), ('backbone', 0.447, 0.369),
                        ('random_length', 0.124, 0.277), ('none', 0.094, 0.111)):
        ck.value(f'RGCN expasy7 {edges}', m('RGCN', 'expasy7', edges), a)
        ck.value(f'RGCN identity {edges}', m('RGCN', 'identity', edges), b)
    for nf, lo, hi in (('expasy7', 0.294, 0.520), ('identity', 0.211, 0.479)):
        band = [m('RGCN', nf, 'random_sequence', d) for d in range(6)]
        ck.value(f'RGCN {nf} random_sequence five-seed means, min', min(band), lo)
        ck.value(f'RGCN {nf} random_sequence five-seed means, max', max(band), hi)
    ck.value('GIN identity full', m('GIN', 'identity', 'full'), 0.606)
    ck.value('GIN identity backbone', m('GIN', 'identity', 'backbone'), 0.283)
    cols = ['model', 'config', 'node_features', 'edges', 'draw', 'seed', 'auprc_norm']
    return cols, rows, ck


# ----------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--files', nargs='+',
                   default=['chance', 'development', 'holdout', 'ablation'],
                   choices=['chance', 'development', 'holdout', 'ablation'])
    p.add_argument('--out', default=OUT_DIR)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--allow-failed', action='store_true',
                   help='export files whose checks fail (after review)')
    p.add_argument('--verbose', action='store_true',
                   help='list passing checks, excluded configs and every source')
    args = p.parse_args()

    from llps.data.holdout import dataset_fingerprint
    data = load_dataset(split='all')
    manifest_fp = json.load(open(MANIFEST))['dataset_fingerprint']
    current_fp = dataset_fingerprint(list(data.sequences), data.y)
    print(f'Figure 1a: manifest fingerprint {manifest_fp}, spreadsheet '
          f'{current_fp}: {"MATCH" if manifest_fp == current_fp else "MISMATCH"}')

    runs = load_runs() if {'development', 'ablation'} & set(args.files) else None
    results = []
    for name in args.files:
        print(f'building {name}.csv ...', flush=True)
        extra = None
        if name == 'chance':
            cols, rows, ck = build_chance()
        elif name == 'development':
            cols, rows, ck, extra = build_development(runs, args.workers)
        elif name == 'holdout':
            cols, rows, ck, extra = build_holdout()
        else:
            cols, rows, ck = build_ablation(runs)
        export = ck.passed or args.allow_failed
        path = os.path.join(args.out if export else FAILED_DIR, f'{name}.csv')
        write_csv(path, cols, rows)
        results.append((name, len(rows), ck, path, export, extra))

    print()
    for name, n, ck, path, export, extra in results:
        print(ck.report(args.verbose))
        state = 'EXPORTED' if export else 'NOT EXPORTED (checks failed)'
        print(f'  -> {state}: {os.path.relpath(path, REPO)} ({n} rows)')
        if name == 'development' and extra:
            by_reason = defaultdict(list)
            for cfg, why in extra:
                by_reason[why].append(cfg)
            for why, cfgs in by_reason.items():
                print(f'  not exported, {why}: {len(cfgs)} config(s)'
                      + (f': {", ".join(cfgs)}' if args.verbose else ''))
        if name == 'holdout' and extra:
            if args.verbose:
                print('  sources:\n' + '\n'.join(f'    {line}' for line in extra))
            else:
                counts = defaultdict(int)
                for line in extra:
                    src = line.split(': ', 1)[1]
                    counts[os.path.dirname(src) or src] += 1
                print('  sources: ' + ', '.join(f'{src} ({k})'
                                              for src, k in counts.items()))
    return 0 if all(r[4] for r in results) else 1


if __name__ == '__main__':
    sys.exit(main())
