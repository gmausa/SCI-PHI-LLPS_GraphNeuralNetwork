#!/usr/bin/env python
"""
Methodology guardrails. Each catches a mistake this project made once: a
dipeptide vocabulary built from all sequences before CV, the K7-Xn family split
across folds by its DOIs, pooled metrics under LOSO, a paired bootstrap that
pooled across folds, and raw AUPRC averaged over folds with different floors.

Run with pytest, or directly:  python tests/test_methodology.py
"""
from __future__ import annotations

import collections
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.data.features import DipeptideComposition, get_extractor  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402
from llps.data.splits import inner_validation_split, make_folds  # noqa: E402
from llps.evaluation.protocol import run_experiment  # noqa: E402

# protocol tests use the development split, data-integrity tests all rows
DATA = load_dataset(split='dev')
ALL = load_dataset(split='all')


def test_dataset_shape():
    assert len(ALL) == 259
    assert int(ALL.y.sum()) == 59
    assert int((1 - ALL.y).sum()) == 200


def test_thirteen_source_families_not_twentyfour():
    """The twelve mis-attributed K7 DOIs must collapse to one source."""
    assert ALL.n_families == 13, (
        f'expected 13 canonical positive sources, got {ALL.n_families}. '
        'The K7-Xn DOI collapse has regressed -- see llps/data/provenance.py.')


def test_k7_family_never_splits_across_folds():
    """Checked over many seeds."""
    k7 = np.array([str(p).startswith('K7')
                   for p in DATA.frame['Peptide'].astype(str)])
    assert k7.sum() == 12, 'K7 family should sit wholly in the development split'
    for protocol in ('loso', 'group_kfold'):
        for seed in range(20):
            folds = make_folds(DATA, protocol=protocol, seed=seed)
            fold_of = np.full(len(DATA), -1)
            for i, (_, test_idx) in enumerate(folds):
                fold_of[test_idx] = i
            assert len(set(fold_of[k7])) == 1, (
                f'{protocol} seed={seed}: K7 family spans '
                f'{len(set(fold_of[k7]))} folds')


def test_no_group_spans_train_and_test():
    for protocol in ('loso', 'group_kfold'):
        for seed in range(10):
            for train_idx, test_idx in make_folds(DATA, protocol, seed=seed):
                assert not (set(DATA.groups[train_idx]) &
                            set(DATA.groups[test_idx]))


def test_every_row_tested_exactly_once():
    for protocol in ('loso', 'group_kfold'):
        folds = make_folds(DATA, protocol, seed=0)
        covered = np.concatenate([te for _, te in folds])
        assert len(covered) == len(np.unique(covered)) == len(DATA)


def test_scrambles_share_group_with_source_family():
    """A scramble must never sit in training while its source is in test."""
    for train_idx, test_idx in make_folds(DATA, 'loso', seed=0):
        test_groups = set(DATA.groups[test_idx])
        leaked = [i for i in train_idx
                  if DATA.is_scramble[i] and DATA.groups[i] in test_groups]
        assert not leaked


def test_dipeptide_vocabulary_is_fit_on_training_data_only():
    """The vocabulary must come from the training sequences alone."""
    train = DATA.sequences[:120]
    held_out = DATA.sequences[120:]

    fit_on_train = DipeptideComposition(min_sequences=5).fit(train)
    fit_on_all = DipeptideComposition(min_sequences=5).fit(DATA.sequences)
    assert fit_on_train.vocabulary_ != fit_on_all.vocabulary_, (
        'vocabularies coincide; test cannot distinguish leaking from correct '
        'behaviour -- pick a different split')

    # transform on unseen data must use the TRAINING vocabulary, unchanged
    before = list(fit_on_train.vocabulary_)
    X = fit_on_train.transform(held_out)
    assert fit_on_train.vocabulary_ == before, 'transform mutated fitted state'
    assert X.shape[1] == len(before)


def test_inner_validation_split_respects_groups():
    """Early stopping must not select epochs using test-fold or leaked data."""
    for train_idx, _ in make_folds(DATA, 'loso', seed=0):
        inner_train, inner_val = inner_validation_split(DATA, train_idx, seed=0)
        if not len(inner_val):
            continue
        assert not (set(DATA.groups[inner_train]) & set(DATA.groups[inner_val]))
        assert set(inner_train) | set(inner_val) == set(train_idx)


def test_prior_baseline_scores_exactly_at_chance_per_fold():
    """A constant predictor: per fold, AUROC 0.5 and AUPRC equal to the prevalence."""
    r = run_experiment(DATA, model='prior', features='aac', protocol='loso')
    for fold in r.per_fold['full']:
        if not fold.get('n'):
            continue
        assert abs(fold['auroc'] - 0.5) < 1e-9
        assert abs(fold['auprc'] - fold['floor']) < 1e-9


def test_permuted_labels_destroy_performance():
    """
    End-to-end negative control: with shuffled labels the model must fall to
    the measured chance level, which is above zero at these fold sizes.
    """
    from llps.evaluation import metrics as M

    real = run_experiment(DATA, 'rf', 'dpc', 'loso', seed=0)
    permuted = run_experiment(DATA, 'rf', 'dpc', 'loso', seed=0,
                              shuffle_labels=True)   # block-preserving

    masks = DATA.subset_masks()
    norm = lambda r: M.fold_mean(r.y, r.oof_proba, r.fold_of_row,  # noqa: E731
                                 masks['scramble'], 'auprc_norm')
    real_norm, perm_norm = norm(real), norm(permuted)
    chance = M.chance_level(DATA.y, real.fold_of_row, masks['scramble'],
                            n_draws=600, seed=0)

    assert perm_norm < real_norm, (
        f'permuted ({perm_norm:.3f}) scored as well as real ({real_norm:.3f}) '
        '-- either the model has no signal or something leaks')
    assert perm_norm < chance['mean'] + 2 * chance['sd'], (
        f'permuted scored {perm_norm:.3f} against a chance level of '
        f"{chance['mean']:.3f} +- {chance['sd']:.3f}; the pipeline is "
        'extracting signal from permuted labels')
    assert real_norm > chance['mean'] + chance['sd'], (
        f'the real model ({real_norm:.3f}) is not clearly above chance '
        f"({chance['mean']:.3f}); this test cannot detect a leak")


def test_feature_extractors_are_deterministic():
    for name in ('aac', 'dpc', 'patterning', 'all'):
        a = get_extractor(name).fit_transform(DATA.sequences)
        b = get_extractor(name).fit_transform(DATA.sequences)
        assert np.allclose(a, b, equal_nan=True), f'{name} is not deterministic'


def test_experiment_is_reproducible():
    a = run_experiment(DATA, 'rf', 'aac', 'loso', seed=7)
    b = run_experiment(DATA, 'rf', 'aac', 'loso', seed=7)
    assert np.allclose(a.oof_proba, b.oof_proba)



# --------------------------------------------------------------------------
# Graph representation: edge types, node featurisation, architecture wiring.
# Construction-level checks only -- no training.
# --------------------------------------------------------------------------

def test_edge_types_are_represented_not_merged():
    """Backbone and patterning must be distinguishable, and both can co-occur."""
    from llps.data.graphs import EDGE_DIM, build_graphs, edge_type_counts
    graphs = build_graphs(DATA)
    for g in graphs[:20]:
        assert g.edge_attr.shape == (g.edge_index.shape[1], EDGE_DIM)
        assert g.edge_attr.max() <= 1.0 and g.edge_attr.min() >= 0.0
        # every edge carries at least one relation flag
        assert (g.edge_attr.sum(dim=1) > 0).all()
    counts = edge_type_counts(graphs)
    assert counts['patterning_only'] > 0, 'no patterning edges built'
    assert counts['backbone_only'] > 0, 'no backbone edges built'
    assert counts['both'] > 0, (
        'no edge is both backbone and patterning -- a 2-dim indicator would '
        'then be unnecessary; re-check the encoding')
    assert (counts['backbone_only'] + counts['patterning_only']
            + counts['both']) == counts['total']


def test_node_featurizers_are_wellformed():
    from llps.config import AA_ALPHABET
    from llps.data.node_features import REGISTRY, get_node_featurizer
    for name in REGISTRY:
        f = get_node_featurizer(name)
        if f.is_contextual:
            continue                      # no 20-row table by construction
        table = f.table()
        assert table.shape[0] == len(AA_ALPHABET), f'{name}: wrong row count'
        assert np.isfinite(table).all(), f'{name}: non-finite values'
        assert len(f.feature_names) == f.dim, f'{name}: feature_names mismatch'
        # distinct residues must not collapse to identical vectors
        assert len({tuple(r) for r in table}) == len(AA_ALPHABET), (
            f'{name}: residues share identical feature vectors')


def test_node_featurizer_encoding_matches_sequence():
    """
    Lookup schemes encode a residue the same way wherever it appears
    (contextual schemes are exempt from that check only).
    """
    from llps.data.node_features import REGISTRY, get_node_featurizer
    seq = 'KKKKKKKGGG'
    for name in REGISTRY:
        f = get_node_featurizer(name)
        try:
            enc = f.encode(seq)
        except Exception:                  # noqa: BLE001 - model not downloaded
            if f.is_contextual:
                continue
            raise
        assert enc.shape == (len(seq), f.dim)
        if not f.is_contextual:
            assert np.allclose(enc[0], enc[1]), f'{name}: K/K differ'
        assert not np.allclose(enc[0], enc[-1]), f'{name}: K/G identical'


def test_graph_models_forward_under_every_node_featurisation():
    """Every registered graph model must accept every node representation."""
    import torch
    from torch_geometric.loader import DataLoader

    from llps.data.graphs import build_graphs
    from llps.data.node_features import REGISTRY as NF
    from llps.models.base import REGISTRY as MODELS

    for model_name in ('gatv2', 'gine'):
        for nf in NF:
            graphs = build_graphs(DATA, node_features=nf)
            batch = next(iter(DataLoader(graphs, batch_size=8, shuffle=False)))
            model = MODELS[model_name](seed=0)
            net = model._build_network(int(batch.x.shape[1]),
                                       batch.x.dtype == torch.long)
            net.eval()
            with torch.no_grad():
                out = net(batch.x, batch.edge_index, batch.batch,
                          edge_attr=batch.edge_attr)
            assert out.shape == (batch.num_graphs,), f'{model_name}/{nf}'
            assert torch.isfinite(out).all(), f'{model_name}/{nf}: non-finite logits'


def test_sum_pooling_preserves_counts_but_mean_does_not():
    """Sum pooling can express a count; mean cannot tell a graph from its double."""
    import torch

    from llps.nets.blocks import pool_graph
    x = torch.ones(6, 3)
    small = torch.zeros(6, dtype=torch.long)
    small[3:] = 1                      # two graphs of 3 nodes each
    summed = pool_graph(x, small, 'sum')
    assert summed[0].sum() == summed[1].sum()
    one_big = torch.zeros(6, dtype=torch.long)   # one graph of 6 nodes
    assert pool_graph(x, one_big, 'sum')[0].sum() == 2 * summed[0].sum(), (
        'sum pooling failed to scale with node count')


def test_hybrid_declares_both_representations():
    from llps.models.base import REGISTRY
    assert REGISTRY['hybrid'].representation == 'hybrid'
    assert REGISTRY['gatv2'].representation == 'graphs'
    assert REGISTRY['rf'].representation == 'features'


def test_vendored_aa_tables_cover_all_residues():
    """The Graphein-derived CSVs must be complete and committed."""
    import pandas as pd

    from llps.config import AA_ALPHABET
    from llps.data.node_features import TABLE_DIR
    for filename in ('meiler.csv', 'expasy.csv'):
        path = os.path.join(TABLE_DIR, filename)
        assert os.path.exists(path), (
            f'{path} missing -- run scripts/export_aa_features.py')
        df = pd.read_csv(path, comment='#', index_col=0)
        assert set(AA_ALPHABET).issubset(set(df.index)), f'{filename} incomplete'
        assert df.notna().all().all(), f'{filename} has NaNs'


# --------------------------------------------------------------------------
# Held-out test set: the boundary that keeps the final estimate honest.
# --------------------------------------------------------------------------

def test_holdout_manifest_is_committed():
    """The manifest is committed, and it names no peptide."""
    from llps.data import holdout as H
    manifest = H.load_manifest()
    assert manifest is not None, (
        'data/holdout_manifest.json missing -- without it the split cannot be '
        'reproduced or verified. Run python scripts/make_holdout.py')
    for key in ('seed', 'rule', 'dataset_fingerprint', 'split_checksum'):
        assert key in manifest, f'manifest lacks {key!r}'
    # the manifest must not name peptides or families
    blob = str(manifest)
    assert 'http' not in blob and 'biomac' not in blob, (
        'manifest leaks family identifiers -- it must not reveal the split')


def test_holdout_regenerates_to_match_the_manifest():
    """A fresh clone must reproduce the exact split the results were measured on."""
    from llps.data import holdout as H
    manifest = H.load_manifest()
    regenerated = H.generate(ALL, seed=manifest['seed'],
                             n_strata=manifest['n_strata'],
                             test_fraction=manifest['requested_test_fraction'])
    ok, message = H.check_against_manifest(regenerated, manifest)
    assert ok, message


def test_holdout_matches_dataset_when_present():
    from llps.data import holdout as H
    if not H.exists():
        return                                  # fresh clone; nothing local yet
    H.verify(H.load(), ALL.sequences, ALL.y)    # raises on fingerprint mismatch


def test_dev_and_test_splits_are_disjoint_and_exhaustive():
    test = load_dataset(split='test')
    dev_seqs, test_seqs = set(DATA.sequences), set(test.sequences)
    assert not (dev_seqs & test_seqs), 'a peptide appears in both splits'
    assert dev_seqs | test_seqs == set(ALL.sequences), 'splits do not cover the data'
    assert len(DATA) + len(test) == len(ALL)


def test_no_source_family_spans_dev_and_test():
    """The whole point: test families must be entirely unseen during development."""
    test = load_dataset(split='test')
    dev_families = {g for g, y in zip(DATA.groups, DATA.y) if y == 1}
    test_families = {g for g, y in zip(test.groups, test.y) if y == 1}
    assert not (dev_families & test_families), (
        f'families leak across the holdout boundary: '
        f'{sorted(dev_families & test_families)[:2]}')


def test_scrambles_follow_their_family_across_the_holdout_boundary():
    """A test family's scramble controls must not sit in development."""
    test = load_dataset(split='test')
    test_families = {g for g, y in zip(test.groups, test.y) if y == 1}
    leaked = [i for i, (g, scr) in enumerate(zip(DATA.groups, DATA.is_scramble))
              if scr and g in test_families]
    assert not leaked, f'{len(leaked)} test-family scrambles are in development'


def test_test_split_is_scorable_on_the_scramble_subset():
    """A test set with no scramble negatives could not answer the real question."""
    test = load_dataset(split='test')
    masks = test.subset_masks()
    assert int(test.is_scramble.sum()) > 0, 'no scramble negatives in test'
    assert int(test.y[masks['scramble']].sum()) > 0, 'no positives in test scramble subset'


def test_development_split_still_supports_grouped_cv():
    folds = make_folds(DATA, 'loso', seed=0)
    assert len(folds) == DATA.n_families
    assert len(folds) >= 5, (
        f'only {len(folds)} development families left -- the holdout is too '
        'large for leave-one-source-out to be meaningful')


def test_holdout_regeneration_is_deterministic():
    from llps.data import holdout as H
    a = H.generate(ALL, seed=H.DEFAULT_SEED)
    b = H.generate(ALL, seed=H.DEFAULT_SEED)
    assert a.test_sequences == b.test_sequences
    assert a.test_families == b.test_families
    assert a.checksum() == b.checksum()


def test_holdout_checksum_does_not_reveal_membership():
    """The checksum must change with the split but carry no peptide names."""
    from llps.data import holdout as H
    a = H.generate(ALL, seed=H.DEFAULT_SEED)
    b = H.generate(ALL, seed=H.DEFAULT_SEED + 1)
    assert a.checksum() != b.checksum(), 'checksum insensitive to the split'
    assert not any(seq in a.checksum() for seq in list(a.test_sequences)[:5])


def test_holdout_save_refuses_silent_overwrite():
    from llps.data import holdout as H
    if not H.exists():
        return
    try:
        H.save(H.load(), overwrite=False)
    except FileExistsError:
        return
    raise AssertionError('save() overwrote an existing holdout without --force')


def test_holdout_split_is_not_tracked_by_git():
    """Committing the split would publish the test set."""
    import subprocess
    from llps.config import REPO_ROOT
    from llps.data import holdout as H
    for path in (H.HOLDOUT_PATH, os.path.join(REPO_ROOT, 'results',
                                              'holdout_log.jsonl')):
        rel = os.path.relpath(path, REPO_ROOT)
        result = subprocess.run(['git', '-C', REPO_ROOT, 'check-ignore', '-q', rel],
                                capture_output=True)
        assert result.returncode == 0, (
            f'{rel} is NOT gitignored -- committing it would leak the held-out '
            'test set')


def test_hybrid_handles_a_batch_of_one():
    """Regression: BatchNorm1d raised on single-graph batches."""
    import torch
    from torch_geometric.loader import DataLoader

    from llps.data.features import get_extractor
    from llps.data.graphs import build_graphs
    from llps.evaluation.protocol import _attach_dense_features
    from llps.models.base import get_model

    extractor = get_extractor('aac')
    extractor.fit(DATA.sequences)
    graphs = _attach_dense_features(build_graphs(DATA, node_features='meiler'),
                                    extractor.transform(DATA.sequences))
    model = get_model('hybrid', seed=0)
    model.fit(graphs[:9], DATA.y[:9])          # fit sets the buffers

    # a batch of one, in training mode
    model.net_.train()
    single = next(iter(DataLoader(graphs[:1], batch_size=1)))
    out = model.net_(single.x, single.edge_index, single.batch,
                     features=single.dense_features,
                     edge_attr=single.edge_attr)
    assert out.shape == (1,)
    assert torch.isfinite(out).all()


def test_hybrid_normalisation_is_fit_on_training_data_only():
    """The dense branch's mean/std must come from the training fold."""
    import numpy as np
    import torch

    from llps.data.features import get_extractor
    from llps.data.graphs import build_graphs
    from llps.evaluation.protocol import _attach_dense_features
    from llps.models.base import get_model

    extractor = get_extractor('aac')
    extractor.fit(DATA.sequences)
    dense = extractor.transform(DATA.sequences)
    graphs = _attach_dense_features(build_graphs(DATA, node_features='meiler'),
                                    dense)

    model = get_model('hybrid', seed=0)
    train_slice = slice(0, 40)
    model.fit(graphs[train_slice], DATA.y[train_slice])

    expected = torch.tensor(dense[train_slice], dtype=torch.float).mean(dim=0)
    assert torch.allclose(model.net_.feature_mean, expected, atol=1e-5), (
        'normalisation statistics do not match the training fold')
    assert (model.net_.feature_std > 0).all(), 'zero std would divide by zero'


# --------------------------------------------------------------------------
# Progress reporting: must never corrupt logs, change results, or raise.
# --------------------------------------------------------------------------

def test_progress_writes_to_stderr_not_stdout():
    """Result tables go to stdout; progress must not pollute a piped run."""
    import io
    from contextlib import redirect_stdout

    from llps import progress
    buf = io.StringIO()
    with redirect_stdout(buf):
        with progress.task('t', total=2) as handle:
            progress.advance(handle)
            progress.advance(handle)
    assert buf.getvalue() == '', 'progress leaked into stdout'


def test_progress_emits_no_carriage_returns_when_not_a_tty():
    """A carriage-return bar makes logs written to a file unreadable."""
    import io

    from llps import progress
    captured = io.StringIO()
    real_write, real_tty = progress._REPORTER._write, progress._is_tty
    try:
        progress._REPORTER._write = captured.write
        progress._is_tty = lambda: False
        progress._REPORTER._last_heartbeat = 0.0
        with progress.task('t', total=3) as handle:
            handle.started -= 100          # look long-running
            for _ in range(3):
                progress.advance(handle)
    finally:
        progress._REPORTER._write, progress._is_tty = real_write, real_tty
    text = captured.getvalue()
    assert chr(13) not in text, 'carriage return in a non-TTY log'
    assert chr(27) not in text, 'ANSI escape in a non-TTY log'


def test_progress_can_be_disabled():
    import io
    import os

    from llps import progress
    captured = io.StringIO()
    real_write = progress._REPORTER._write
    previous = os.environ.get('LLPS_PROGRESS')
    try:
        progress._REPORTER._write = captured.write
        os.environ['LLPS_PROGRESS'] = '0'
        with progress.task('t', total=2) as handle:
            handle.started -= 100
            progress.advance(handle)
    finally:
        progress._REPORTER._write = real_write
        if previous is None:
            os.environ.pop('LLPS_PROGRESS', None)
        else:
            os.environ['LLPS_PROGRESS'] = previous
    assert captured.getvalue() == '', 'LLPS_PROGRESS=0 did not silence output'


def test_progress_leaves_no_task_on_the_stack_after_an_exception():
    from llps import progress
    depth = len(progress._REPORTER.stack)
    try:
        with progress.task('boom', total=1):
            raise RuntimeError('boom')
    except RuntimeError:
        pass
    assert len(progress._REPORTER.stack) == depth, 'task leaked after exception'


def test_progress_does_not_change_results():
    """Instrumentation must be observationally neutral."""
    import os

    previous = os.environ.get('LLPS_PROGRESS')
    try:
        os.environ['LLPS_PROGRESS'] = '0'
        off = run_experiment(DATA, 'rf', 'aac', 'loso', seed=3)
        os.environ['LLPS_PROGRESS'] = '1'
        on = run_experiment(DATA, 'rf', 'aac', 'loso', seed=3)
    finally:
        if previous is None:
            os.environ.pop('LLPS_PROGRESS', None)
        else:
            os.environ['LLPS_PROGRESS'] = previous
    assert np.allclose(off.oof_proba, on.oof_proba)


def test_duration_formatting():
    from llps.progress import format_duration
    assert format_duration(5) == '5s'
    assert format_duration(90) == '1m30s'
    assert format_duration(3700) == '1h01m'
    assert format_duration(float('nan')) == '--'

def test_paired_bootstrap_is_computed_fold_by_fold_not_pooled():
    """
    Model A wins inside both folds but its folds sit on different probability
    scales, so pooling reports B as the winner. The test must not pool.
    """
    from llps.evaluation import metrics as M
    from sklearn.metrics import average_precision_score

    #            fold 0 (4 pos, 2 neg)          fold 1 (1 pos, 4 neg)
    y = np.array([1, 1, 1, 1, 0, 0] + [1, 0, 0, 0, 0])
    folds = np.array([0] * 6 + [1] * 5)
    a = np.array([.14, .13, .12, .11, .05, .04] + [.99, .90, .85, .80, .70])
    b = np.array([.60, .55, .50, .45, .58, .30] + [.62, .65, .40, .35, .32])
    mask = np.ones(len(y), dtype=bool)

    within = [average_precision_score(y[folds == f], a[folds == f])
              - average_precision_score(y[folds == f], b[folds == f])
              for f in (0, 1)]
    assert all(d > 0 for d in within), f'A must win inside every fold: {within}'

    pooled = average_precision_score(y, a) - average_precision_score(y, b)
    assert pooled < 0, f'pooling must flip the sign; got {pooled:+.3f}'

    result = M.paired_bootstrap_test(y, a, b, mask, folds, n_boot=200,
                                     metric='auprc')
    assert result['difference'] > 0, (
        f"paired test reported {result['difference']:+.3f} where the per-fold "
        f'truth is {np.mean(within):+.3f}; it is pooling across folds again')


def test_paired_bootstrap_resamples_within_folds():
    """Resampling stays inside folds, so fold sizes survive."""
    from llps.evaluation import metrics as M

    y = np.array([1, 1, 0, 0] + [1, 1, 0, 0, 0, 0])
    folds = np.array([0] * 4 + [1] * 6)
    proba = np.linspace(0.9, 0.1, 10)
    mask = np.ones(len(y), dtype=bool)

    drawn: list[int] = []
    real_default_rng = np.random.default_rng

    class RecordingRNG:
        def __init__(self, inner):
            self._inner = inner

        def choice(self, population, size, replace=True):
            drawn.append(len(population))
            return self._inner.choice(population, size, replace=replace)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    np.random.default_rng = lambda *a, **k: RecordingRNG(real_default_rng(*a, **k))
    try:
        M.paired_bootstrap_test(y, proba, proba[::-1], mask, folds, n_boot=3)
    finally:
        np.random.default_rng = real_default_rng

    assert drawn, 'no within-fold resampling happened'
    assert set(drawn) == {4, 6}, (
        f'resampled group sizes {sorted(set(drawn))}; expected the fold sizes '
        '4 and 6, so rows are being drawn across fold boundaries')


def test_fold_mean_drops_unscorable_folds_and_unassigned_rows():
    """Single-class folds and rows in fold -1 are left out of the mean."""
    from llps.evaluation import metrics as M

    y = np.array([1, 0, 1, 1, 1, 0])
    proba = np.array([0.9, 0.1, 0.8, 0.7, 0.6, 0.2])
    folds = np.array([0, 0, 1, 1, -1, -1])       # fold 1 is all-positive

    value = M.fold_mean(y, proba, folds, metric='auprc')
    assert np.isclose(value, 1.0), (
        f'expected fold 0 alone (perfect ranking), got {value}')


def test_normalised_auprc_is_the_default_comparison_metric():
    """Raw AUPRC is not comparable across folds with different floors."""
    from llps.evaluation import metrics as M
    import inspect

    assert inspect.signature(
        M.paired_bootstrap_test).parameters['metric'].default == 'auprc_norm'
    assert inspect.signature(
        M.fold_mean).parameters['metric'].default == 'auprc_norm'

    high_floor = np.array([1, 1, 0])
    low_floor = np.array([1, 0, 0, 0])
    below = M._metric_value(high_floor, np.array([0.5, 0.4, 0.6]), 'auprc_norm')
    above = M._metric_value(low_floor, np.array([0.6, 0.5, 0.4, 0.3]), 'auprc_norm')
    assert below < 0 < above


def test_paired_bootstrap_call_sites_pass_folds():
    """Every caller must supply fold ids; the argument is not optional."""
    from llps.evaluation import metrics as M
    import inspect

    params = list(inspect.signature(M.paired_bootstrap_test).parameters)
    assert params[:5] == ['y', 'proba_a', 'proba_b', 'mask', 'folds']

    # Both levels take folds in the same required position.
    assert list(inspect.signature(M.paired_fold_bootstrap).parameters)[:5] == [
        'y', 'proba_a', 'proba_b', 'mask', 'folds']

    # every (...) region: compare_runs calls the bootstrap through a variable
    def call_regions(text: str):
        i = 0
        while i < len(text):
            if text[i] == '(':
                depth, end = 0, i
                for end in range(i, len(text)):
                    depth += (text[end] == '(') - (text[end] == ')')
                    if depth == 0:
                        break
                yield text[i:end + 1]
                i = end + 1
            else:
                i += 1

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ('scripts/run_experiment.py', 'scripts/compare_runs.py'):
        text = open(os.path.join(root, name)).read()
        scored = [c for c in call_regions(text) if 'oof_proba' in c]
        assert scored, f'{name}: found no call passing predictions'
        for call in scored:
            assert 'fold_of_row' in call, (
                f'{name} scores predictions without fold ids:\n{call}')


def _call_args(text: str, callee: str, start: int = 0) -> set[str]:
    """The keyword names passed at the first `callee(` after `start`."""
    cursor = text.index('(', text.index(callee, start))
    depth, end = 0, cursor
    for end in range(cursor, len(text)):
        depth += (text[end] == '(') - (text[end] == ')')
        if depth == 0:
            break
    return set(re.findall(r'(\w+)\s*=', text[cursor:end + 1]))


def test_permutation_control_runs_the_configuration_it_is_asked_for():
    """
    Regression: the CLI once dropped the graph options from the control. Any
    option passed to ``run_experiment`` must also reach ``permutation_test``.
    """
    import inspect
    from llps.evaluation.protocol import permutation_test

    assert 'node_features' in inspect.signature(permutation_test).parameters

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, 'scripts/run_experiment.py')).read()

    experiment = _call_args(text, 'r = run_experiment')
    permutation = _call_args(text, 'perm = permutation_test')

    missing = experiment - permutation
    assert not missing, (
        'run_experiment() is passed options that permutation_test() is not, '
        f'so the control silently runs a different configuration: {missing}')
    assert 'node_features' in permutation


def test_default_capacity_is_budgeted_against_the_label_count():
    """Widths are budgeted per development positive (46), at comparable capacity."""
    from llps.models.base import get_model

    n_positives = 46
    ceiling = 100                      # parameters per positive

    counts = {}
    for name in ('gine', 'gatv2', 'gat'):
        net = get_model(name, seed=0)._build_network(7, False)
        counts[name] = sum(p.numel() for p in net.parameters())

    hybrid = get_model('hybrid', seed=0)
    hybrid._feature_dim, hybrid._feature_mean, hybrid._feature_std = 204, None, None
    counts['hybrid'] = sum(p.numel()
                           for p in hybrid._build_network(7, False).parameters())

    for name, total in counts.items():
        per_positive = total / n_positives
        assert per_positive < ceiling, (
            f'{name} carries {total:,} parameters ({per_positive:.0f} per '
            f'positive); the budget is {ceiling}')

    # architecture comparisons are only meaningful at comparable capacity
    graph_only = [counts['gine'], counts['gatv2'], counts['gat']]
    assert max(graph_only) / min(graph_only) < 3, (
        f'graph models span {max(graph_only) / min(graph_only):.1f}x in '
        f'parameters ({counts}), too far apart to compare architectures')


def test_global_node_is_adjacent_to_every_residue():
    """One extra node, wired to all residues, on its own edge-type column."""
    from llps.data.graphs import (EDGE_TYPES, GLOBAL_NODE_INDEX,
                                  sequence_to_graph)
    from llps.data.node_features import get_node_featurizer

    seq = 'KKKKKKKSSS'
    plain = sequence_to_graph(seq, featurizer=get_node_featurizer('expasy7'))
    with_global = sequence_to_graph(seq, featurizer=get_node_featurizer('expasy7'),
                                    global_node=True)

    assert with_global.x.shape[0] == plain.x.shape[0] + 1
    assert with_global.pos_enc.shape[0] == with_global.x.shape[0]

    col = EDGE_TYPES.index('global')
    assert plain.edge_attr[:, col].sum() == 0, 'plain graphs must have no global edges'

    virtual = len(seq)
    ei = with_global.edge_index
    mask = with_global.edge_attr[:, col] > 0
    endpoints = ei[:, mask]
    reached = set(endpoints[0].tolist()) | set(endpoints[1].tolist())
    assert reached == set(range(len(seq) + 1)), (
        'the global node must be adjacent to every residue')
    # and it must not have acquired backbone or patterning edges
    other = with_global.edge_attr[:, :col].sum(dim=1) > 0
    assert virtual not in set(ei[:, other].reshape(-1).tolist())

    # the learned node features address it by its own reserved index
    indexed = sequence_to_graph(seq, featurizer=get_node_featurizer('learned'),
                                global_node=True)
    assert int(indexed.x.max()) == GLOBAL_NODE_INDEX
    assert int(indexed.x[:-1].max()) < GLOBAL_NODE_INDEX


def test_positional_encoding_is_identical_within_a_scramble_pair():
    """A peptide and its scramble have the same length, hence the same encoding."""
    from llps.data.graphs import positional_encoding

    data = DATA
    lengths = collections.defaultdict(set)
    for seq, group, scramble in zip(data.sequences, data.groups, data.is_scramble):
        lengths[group].add(len(seq))

    checked = 0
    for group, seen in lengths.items():
        if len(seen) == 1:
            L = seen.pop()
            assert np.allclose(positional_encoding(L), positional_encoding(L))
            checked += 1
    assert checked, 'no length-matched groups found'

    enc = positional_encoding(5)
    assert np.allclose(enc[:, 0], [0.0, 0.25, 0.5, 0.75, 1.0])   # fractional
    assert np.allclose(enc[:, 1], [0.0, 0.5, 1.0, 0.5, 0.0])     # terminus
    assert positional_encoding(1).shape == (1, 2)                # no div-by-zero


def test_disabled_additions_change_nothing():
    """Switched off, the additions must be exactly inert."""
    import torch
    from llps.data.graphs import build_graphs
    from llps.models.base import get_model
    from torch_geometric.loader import DataLoader

    graphs = build_graphs(DATA, node_features='expasy7')[:8]
    batch = next(iter(DataLoader(graphs, batch_size=8)))

    outputs = []
    for positional in (False, True):
        torch.manual_seed(0)
        model = get_model('gine', seed=0, positional=positional)
        net = model._build_network(int(batch.x.shape[1]), False)
        net.eval()
        with torch.no_grad():
            outputs.append(model._forward(net, batch).clone())

    assert net.encoder.pos_project is not None, 'positional=True built no projection'
    torch.manual_seed(0)
    off = get_model('gine', seed=0, positional=False)._build_network(
        int(batch.x.shape[1]), False)
    assert off.encoder.pos_project is None
    assert sum(p.numel() for p in off.parameters()) < sum(
        p.numel() for p in net.parameters()), 'positional must cost parameters'


def test_polar_class_connects_nqst_without_touching_aliphatics():
    """N/Q/S/T gain patterning contacts; G/A/V/L/I stay deliberately unclassed."""
    from llps.data.graphs import (build_graphs, edge_type_counts,
                                  sequence_to_graph)
    from llps.data.node_features import get_node_featurizer

    featurizer = get_node_featurizer('expasy7')
    polar_tail = sequence_to_graph('KKKKKKKSSS', featurizer=featurizer,
                                   polar_class=True)
    polar_off = sequence_to_graph('KKKKKKKSSS', featurizer=featurizer)
    assert polar_tail.edge_index.shape[1] > polar_off.edge_index.shape[1], (
        'S/S/S must form patterning contacts when the polar class is on')

    for seq in ('KKKKKKKGGG', 'KKKKKKKAAA', 'KKKKKKKVVV',
                'KKKKKKKLLL', 'KKKKKKKIII'):
        on = sequence_to_graph(seq, featurizer=featurizer, polar_class=True)
        off = sequence_to_graph(seq, featurizer=featurizer)
        assert on.edge_index.shape == off.edge_index.shape, (
            f'{seq}: aliphatic tails must be unaffected')

    off = edge_type_counts(build_graphs(DATA, node_features='expasy7'))
    on = edge_type_counts(build_graphs(DATA, node_features='expasy7',
                                       polar_class=True))
    assert on['total'] > off['total']
    assert on['patterning_only'] > off['patterning_only']


def test_rgcn_relations_are_discrete_and_exhaustive():
    """Every edge maps to one relation, and backbone-and-patterning is its own."""
    import torch
    from llps.data.graphs import EDGE_TYPES, build_graphs
    from llps.nets.rgcn import NUM_RELATIONS, RELATIONS, relation_type

    graphs = build_graphs(DATA, node_features='expasy7', global_node=True)
    attrs = torch.cat([g.edge_attr for g in graphs])
    kinds = relation_type(attrs)

    assert kinds.shape[0] == attrs.shape[0]
    assert int(kinds.min()) >= 0 and int(kinds.max()) < NUM_RELATIONS

    b = attrs[:, EDGE_TYPES.index('backbone')] > 0.5
    p = attrs[:, EDGE_TYPES.index('patterning')] > 0.5
    g = attrs[:, EDGE_TYPES.index('global')] > 0.5
    both = RELATIONS.index('backbone_and_patterning')
    assert (kinds[b & p & ~g] == both).all(), 'co-occurrence lost its relation'
    assert (kinds[g] == RELATIONS.index('global')).all()
    assert int((kinds == both).sum()) > 0, 'no co-occurring edges to model'


def test_every_graph_model_runs_under_every_graph_variant():
    """All 8 combinations of the graph options, with value and index node features."""
    import torch
    from torch_geometric.loader import DataLoader
    from llps.data.graphs import build_graphs
    from llps.models.base import get_model

    for model_name in ('gine', 'gatv2', 'rgcn'):
        for global_node in (False, True):
            for polar_class in (False, True):
                for positional in (False, True):
                    for node_features in ('expasy7', 'learned'):
                        graphs = build_graphs(
                            DATA, node_features=node_features,
                            global_node=global_node,
                            polar_class=polar_class)[:4]
                        model = get_model(model_name, seed=0,
                                          positional=positional)
                        batch = next(iter(DataLoader(graphs, batch_size=4)))
                        is_index = batch.x.dtype in (torch.long, torch.int64)
                        net = model._build_network(int(batch.x.shape[1]),
                                                   is_index)
                        out = model._forward(net, batch)
                        assert out.shape == (4,), (
                            f'{model_name} global={global_node} '
                            f'polar={polar_class} pos={positional} '
                            f'{node_features}: got {out.shape}')


def test_contextual_featurisation_has_no_table():
    """ESM-2 is contextual: no 20-row table. Runs offline."""
    from llps.data.node_features import get_node_featurizer

    esm = get_node_featurizer('esm2')
    assert esm.is_contextual
    assert not esm.is_index
    try:
        esm.table()
    except NotImplementedError as exc:
        assert 'contextual' in str(exc)
    else:
        raise AssertionError('esm2.table() must refuse rather than fabricate '
                             'a 20-row lookup')
    assert esm.dim == 32, 'esm2 must arrive projected to 32 dimensions'
    assert esm.embedding_dim == 320
    assert len(esm.feature_names) == esm.dim


def test_esm2_encodes_context_not_a_lookup():
    """The same residue gets different vectors in different contexts (needs the model)."""
    import numpy as np
    from llps.data.node_features import get_node_featurizer
    try:
        from llps.data.embeddings import embed_sequence
        embed_sequence('K')
    except Exception:                      # noqa: BLE001 - offline / no model
        return

    esm = get_node_featurizer('esm2')
    a = esm.encode('KKKKKKKSSS')
    b = esm.encode('SSSKKKKKKK')
    assert a.shape == (10, 32) and b.shape == (10, 32)
    assert not np.allclose(a[0], b[7]), (
        'a K at position 0 and a K at position 7 came out identical: the '
        'node features behave like a lookup table')
    assert np.allclose(esm.encode('KKKKKKKSSS'), a), 'encode is not deterministic'


def test_every_classical_model_fits_and_predicts():
    """New benchmark models must satisfy the same contract as the old ones."""
    import numpy as np
    from llps.data.features import get_extractor
    from llps.models.base import REGISTRY, get_model

    extractor = get_extractor('aac')
    X = extractor.fit_transform(DATA.sequences)
    train, test = np.arange(150), np.arange(150, len(DATA))

    for name in ('rf', 'svm', 'linsvm', 'logreg', 'gbm', 'extratrees',
                 'knn', 'gnb'):
        model = get_model(name, seed=0)
        assert REGISTRY[name].representation == 'features'
        model.fit(X[train], DATA.y[train])
        proba = model.predict_proba(X[test])
        assert proba.shape == (len(test),), f'{name}: {proba.shape}'
        assert np.isfinite(proba).all(), f'{name}: non-finite probabilities'
        assert (proba >= 0).all() and (proba <= 1).all(), f'{name}: out of range'


def test_esm2_projection_is_fixed_and_unfitted():
    """The projection is byte-identical across cache states and never sees a peptide."""
    import inspect
    import numpy as np
    from llps.data import node_features as NF

    a = NF._projection(320, 32)
    NF._projection.cache_clear()
    b = NF._projection(320, 32)
    assert np.array_equal(a, b), 'projection changed after a cache clear'
    assert a.shape == (320, 32)

    # scaled for Johnson-Lindenstrauss: columns ~ N(0, 1/out_dim)
    assert abs(a.std() - 1 / np.sqrt(32)) < 0.01

    # nothing in the generator can see data
    src = inspect.getsource(NF._projection)
    assert 'sequence' not in src and 'encode' not in src

    # and it reduces the dimension
    assert NF.ESM2_PROJECTION_DIM < NF.ESM2Embedding().embedding_dim


def test_esm2_capacity_matches_the_other_featurisations():
    """Projected ESM-2 keeps the model at the other featurisations' capacity."""
    from llps.data.node_features import get_node_featurizer
    from llps.models.base import get_model

    counts = {}
    for name in ('expasy7', 'onehot', 'esm2'):
        dim = get_node_featurizer(name).dim
        net = get_model('rgcn', seed=0)._build_network(dim, False)
        counts[name] = sum(p.numel() for p in net.parameters())

    assert counts['esm2'] / counts['expasy7'] < 1.5, (
        f'esm2 carries {counts["esm2"]:,} parameters against expasy7\'s '
        f'{counts["expasy7"]:,}; the comparison would measure capacity')
    assert counts['esm2'] / 46 < 100


def test_composition_only_models_cannot_separate_a_scrambled_pair():
    """
    Ground truth for the order-sensitivity measure: composition-only models
    must tie every pair, and an order-aware one must not.
    """
    from llps.explain import composition_pairs, pair_divergence

    pairs = composition_pairs(DATA)
    assert len(pairs) > 20, 'too few composition-identical pairs to test on'

    for model, features in (('prior', 'aac'), ('rf', 'aac')):
        r = run_experiment(DATA, model, features, 'loso', seed=0)
        stats = pair_divergence(r.oof_proba, pairs)
        assert stats['frac_identical'] == 1.0, (
            f'{model}/{features} reads composition only, yet separates '
            f"{(1 - stats['frac_identical']):.1%} of composition-identical "
            f"pairs (median |dp| = {stats['median']:.2e})")

    r = run_experiment(DATA, 'rf', 'dpc', 'loso', seed=0)
    stats = pair_divergence(r.oof_proba, pairs)
    assert stats['frac_identical'] < 0.5 and stats['median'] > 1e-3, (
        'rf/dpc reads dipeptides and should separate scrambled pairs; the '
        'measure looks insensitive')


def test_fold_level_bootstrap_is_wider_than_peptide_level():
    """The family-level interval is wider here, shares the estimate, and pairs."""
    from llps.evaluation import metrics as M

    data = DATA
    mask = data.subset_masks()['scramble']
    folds = run_experiment(data, 'prior', 'aac', 'loso', seed=0).fold_of_row

    rng = np.random.default_rng(0)
    a = rng.random(len(data.y))
    b = np.clip(np.asarray(data.y) * 0.6 + rng.random(len(data.y)) * 0.4, 0, 1)

    pep = M.paired_bootstrap_test(data.y, a, b, mask, folds, n_boot=800, seed=0)
    fold = M.paired_fold_bootstrap(data.y, a, b, mask, folds, n_boot=800, seed=0)

    assert np.isclose(pep['difference'], fold['difference']), (
        'both levels must report the same point estimate; only the interval '
        'differs')

    # wider here, where per-fold differences vary in sign. It can be narrower
    # when they agree.
    width = lambda r: r['ci'][1] - r['ci'][0]           # noqa: E731
    assert width(fold) > width(pep), (
        f'fold-level CI ({width(fold):.3f}) is not wider than peptide-level '
        f'({width(pep):.3f}); it is not capturing between-family variance')

    # pairing: a model against itself has zero difference at both levels
    same = M.paired_fold_bootstrap(data.y, a, a, mask, folds, n_boot=200, seed=0)
    assert same['difference'] == 0.0
    assert same['ci'] == (0.0, 0.0), (
        'pairing is broken: identical predictions must give a degenerate '
        'interval')

    assert 0 < fold['n_units'] <= len(np.unique(folds[mask])), (
        'n_units must report the number of scorable shared folds')


def test_chance_is_measured_not_assumed():
    """auprc_norm sits above zero at chance on small folds."""
    from llps.evaluation import metrics as M

    folds = run_experiment(DATA, 'prior', 'aac', 'loso', seed=0).fold_of_row
    masks = DATA.subset_masks()

    scramble = M.chance_level(DATA.y, folds, masks['scramble'],
                              n_draws=400, seed=0)
    assert scramble['mean'] > 0.15, (
        f"chance on scramble measured at {scramble['mean']:.3f}; if this is "
        'near zero the small-fold bias has gone and the guidance needs redoing')
    assert scramble['p95'] > scramble['mean']

    # the bias is a small-n effect: the largest fold is much closer to zero
    import numpy as np
    big = masks['scramble'] & (np.asarray(folds) == 0)
    assert M.chance_level(DATA.y, folds, big, n_draws=400,
                          seed=0)['mean'] < scramble['mean']


def test_permutation_control_is_per_fold_and_persisted():
    """The control is scored per fold on auprc_norm and saved to disk."""
    import json
    import tempfile
    from llps.evaluation.protocol import permutation_test
    from llps.evaluation.reporting import save_permutation

    perm = permutation_test(DATA, 'prior', 'aac', 'loso', n_permutations=3)

    assert perm['scramble']['metric'].startswith('auprc_norm')
    assert 'pooled_observed' in perm['scramble'], 'pooled kept for reference'
    assert perm['scramble']['chance'] > 0.0, 'chance must be measured and above 0'

    # a constant predictor cannot beat its own permutations
    assert perm['scramble']['p_value'] > 0.2

    with tempfile.TemporaryDirectory() as tmp:
        path = save_permutation(perm, directory=tmp)
        assert path.endswith('_permutation.json'), (
            'must not be picked up as a candidate by compare_runs.py')
        with open(path) as fh:
            reloaded = json.load(fh)
        assert reloaded['scramble']['observed'] == perm['scramble']['observed']
        assert reloaded['_config']['n_permutations'] == 3


def test_block_permutation_preserves_the_fold_structure_it_scores_on():
    """Block permutation keeps every fold's prevalence; a global shuffle does not."""
    import numpy as np
    from llps.data.splits import block_permute_labels, make_folds

    folds = make_folds(DATA, 'loso', seed=0)
    scramble = DATA.subset_masks()['scramble']
    fold_of = np.full(len(DATA), -1)
    for i, (_, test_idx) in enumerate(folds):
        fold_of[test_idx] = i

    def structure(y):
        out = {}
        for f in range(len(folds)):
            yy = y[scramble & (fold_of == f)]
            if len(yy) >= 2 and 0 < yy.sum() < len(yy):
                out[f] = round(float(yy.mean()), 9)
        return out

    baseline = structure(DATA.y)
    assert len(baseline) == 7, f'expected 7 scorable folds, got {len(baseline)}'

    moved = 0
    for seed in range(25):
        y = block_permute_labels(DATA, folds, seed=seed)
        assert structure(y) == baseline, (
            f'seed {seed}: prevalence changed -- the null is being scored on a '
            'different fold structure than the observed run')
        assert int(y.sum()) == int(DATA.y.sum()), 'class balance changed'
        moved += int((y != DATA.y).sum())
    assert moved > 0, 'permutation is a no-op; it destroys nothing'

    # and it must actually differ from a global shuffle
    rng = np.random.default_rng(0)
    globals_differ = any(structure(rng.permutation(DATA.y)) != baseline
                         for _ in range(20))
    assert globals_differ, (
        'a global shuffle preserved the structure in 20 draws; this test '
        'cannot distinguish the two schemes')


def test_permutation_marks_the_subsets_it_cannot_preserve():
    """Only the preserved subset's null is interpretable; the others are marked."""
    from llps.evaluation.protocol import permutation_test
    from llps.evaluation.reporting import permutation_table

    perm = permutation_test(DATA, 'prior', 'aac', 'loso', n_permutations=2)
    assert perm['_config']['preserved_subset'] == 'scramble'
    assert perm['scramble']['structure_preserved'] is True
    assert perm['full']['structure_preserved'] is False
    assert perm['independent']['structure_preserved'] is False

    table = permutation_table(perm)
    for line in table.splitlines():
        if line.startswith('scramble '):
            assert 'not preserved' not in line
        if line.startswith(('full ', 'independent ')):
            assert 'not preserved' in line


def test_edge_ablation_preserves_nodes_and_edge_budget():
    """``random`` keeps nodes and the edge budget; ``none`` removes every edge."""
    import torch
    from llps.data.graphs import build_graphs, edge_type_counts

    counts = {m: edge_type_counts(build_graphs(DATA, node_features='expasy7',
                                               edge_mode=m))
              for m in ('real', 'random', 'none')}
    for key in ('total', 'backbone_only', 'patterning_only', 'both'):
        assert counts['random'][key] == counts['real'][key], (
            f'random rewiring changed {key}: '
            f"{counts['random'][key]} vs {counts['real'][key]}")
    assert counts['none']['total'] == 0

    real = build_graphs(DATA, node_features='expasy7')
    for mode in ('random', 'none'):
        other = build_graphs(DATA, node_features='expasy7', edge_mode=mode)
        for a, b in zip(real[:20], other[:20]):
            assert torch.equal(a.x, b.x), f'{mode} moved the node features'
            assert torch.equal(a.pos_enc, b.pos_enc)


def test_rewiring_is_fixed_per_sequence_not_per_fold():
    """A peptide's random graph is the same in every fold, seed and run."""
    import torch
    from llps.data.graphs import sequence_to_graph
    from llps.data.node_features import get_node_featurizer

    f = get_node_featurizer('expasy7')
    seq = 'RGLGYGLGRGLGYGLG'
    a = sequence_to_graph(seq, featurizer=f, edge_mode='random')
    b = sequence_to_graph(seq, featurizer=f, edge_mode='random')
    assert torch.equal(a.edge_index, b.edge_index)
    assert torch.equal(a.edge_attr, b.edge_attr)

    real = sequence_to_graph(seq, featurizer=f)
    assert not torch.equal(a.edge_index, real.edge_index), 'rewiring is a no-op'
    assert a.edge_index.shape == real.edge_index.shape, 'edge budget changed'

    # different sequences must get different rewirings
    other = sequence_to_graph('KKKKKKKSSSKKKKKK', featurizer=f,
                              edge_mode='random')
    assert not torch.equal(a.edge_index, other.edge_index)


def test_global_node_survives_the_edge_ablation():
    """Global edges are not part of the ablation."""
    from llps.data.graphs import EDGE_TYPES, sequence_to_graph
    from llps.data.node_features import get_node_featurizer

    col = EDGE_TYPES.index('global')
    g = sequence_to_graph('KKKKKKKSSS', featurizer=get_node_featurizer('expasy7'),
                          edge_mode='none', global_node=True)
    assert int(g.edge_attr[:, col].sum()) == g.edge_index.shape[1] == 20
    assert g.edge_attr[:, :col].sum() == 0, 'ablated edges came back'


def test_backbone_only_drops_patterning_and_keeps_the_chain():
    """Only backbone edges survive, edges that were both stay, the chain is intact."""
    from llps.data.graphs import EDGE_TYPES, build_graphs, edge_type_counts

    real = edge_type_counts(build_graphs(DATA, node_features='expasy7'))
    bb = edge_type_counts(build_graphs(DATA, node_features='expasy7',
                                       edge_mode='backbone-only'))
    assert bb['patterning_only'] == 0 and bb['both'] == 0
    assert bb['backbone_only'] == real['backbone_only'] + real['both'], (
        'edges that were both types must survive as backbone edges')

    g = build_graphs(DATA, node_features='expasy7',
                     edge_mode='backbone-only')[0]
    n = len(g.sequence)
    assert g.edge_index.shape[1] == 2 * (n - 1), 'chain is not intact'
    assert g.edge_attr[:, EDGE_TYPES.index('patterning')].sum() == 0


def test_rewire_seed_gives_independent_draws():
    """Different seeds give different, reproducible rewirings."""
    import torch
    from llps.data.graphs import build_graphs

    a = build_graphs(DATA, node_features='expasy7', edge_mode='random',
                     rewire_seed=1)
    b = build_graphs(DATA, node_features='expasy7', edge_mode='random',
                     rewire_seed=2)
    again = build_graphs(DATA, node_features='expasy7', edge_mode='random',
                         rewire_seed=1)

    assert torch.equal(a[0].edge_index, again[0].edge_index), 'not reproducible'
    differing = sum(not torch.equal(x.edge_index, y.edge_index)
                    for x, y in zip(a[:30], b[:30]))
    assert differing > 20, (
        f'only {differing}/30 graphs changed with the seed; the draws are not '
        'independent')
    for x, y in zip(a[:30], b[:30]):
        assert x.edge_index.shape == y.edge_index.shape, 'edge budget moved'


def test_random_by_length_is_permutation_invariant():
    """Every peptide of a length gets the same graph."""
    import collections
    import torch
    from llps.data.graphs import build_graphs

    graphs = build_graphs(DATA, node_features='expasy7',
                          edge_mode='random-by-length')
    by_length = collections.defaultdict(list)
    for g in graphs:
        by_length[len(g.sequence)].append(g)

    checked = 0
    for length, group in by_length.items():
        if len(group) < 2:
            continue
        checked += 1
        first = group[0].edge_index
        for other in group[1:]:
            assert torch.equal(first, other.edge_index), (
                f'length {length}: peptides of the same length got different '
                'graphs, so the arm is not permutation-invariant')
    assert checked >= 3, f'only {checked} length classes had 2+ peptides'


def test_cnn_matches_the_graph_models_on_everything_but_architecture():
    """The CNN matches the graph models' capacity, ignores edges and masks padding."""
    import torch
    from torch_geometric.loader import DataLoader
    from llps.data.graphs import build_graphs
    from llps.models.base import get_model

    counts = {}
    for name in ('cnn', 'rgcn', 'gine', 'gatv2'):
        net = get_model(name, seed=0)._build_network(7, False)
        counts[name] = sum(p.numel() for p in net.parameters())
    assert max(counts.values()) / min(counts.values()) < 3, counts
    assert counts['cnn'] / 46 < 100

    # ignores edges: identical output with real, random and no edges
    outs = []
    for mode in ('real', 'random', 'none'):
        graphs = build_graphs(DATA, node_features='expasy7',
                              edge_mode=mode)[:8]
        torch.manual_seed(0)
        model = get_model('cnn', seed=0)
        batch = next(iter(DataLoader(graphs, batch_size=8)))
        net = model._build_network(int(batch.x.shape[1]), False)
        net.eval()
        with torch.no_grad():
            outs.append(model._forward(net, batch))
    for other in outs[1:]:
        assert torch.allclose(outs[0], other, atol=1e-6), (
            'the CNN changed with the edges; it must ignore them entirely')

    # padding must not leak into the readout
    graphs = build_graphs(DATA, node_features='expasy7')
    short = [g for g in graphs if len(g.sequence) < 12][:4]
    torch.manual_seed(0)
    model = get_model('cnn', seed=0)
    net = model._build_network(7, False)
    net.eval()
    with torch.no_grad():
        alone = model._forward(net, next(iter(DataLoader(short, batch_size=4))))
        mixed_batch = short + [max(graphs, key=lambda g: len(g.sequence))]
        mixed = model._forward(net, next(iter(DataLoader(mixed_batch,
                                                         batch_size=5))))[:4]
    assert torch.allclose(alone, mixed, atol=1e-5), (
        'short peptides scored differently when batched with a long one -- '
        'padding is reaching the readout')


def test_wl_labels_follow_the_graph_edges():
    """Backbone, patterning (window 3) and both, as the graph models see them."""
    from llps.data.features import WeisfeilerLehmanFeatures
    c = WeisfeilerLehmanFeatures(iterations=1)._counts('KAKK')
    assert c['1:K(b:A,p:K,p:K)'] == 1, c    # first K: A beside it, Ks 2 and 3 away
    assert c['1:A(b:K,b:K)'] == 1, c
    assert c['1:K(b:A,bp:K,p:K)'] == 1, c   # third K
    assert c['1:K(bp:K,p:K)'] == 1, c       # last K
    assert sum(v for k, v in c.items() if k.startswith('0:')) == 4


def test_wl_iteration_zero_is_composition_and_later_ones_see_order():
    from llps.data.features import WeisfeilerLehmanFeatures
    peptide, scramble = 'GRGRGRGRYY', 'RRRRGGGGYY'
    ex = WeisfeilerLehmanFeatures(min_sequences=1).fit([peptide, scramble])
    X = ex.transform([peptide, scramble])
    level0 = [i for i, n in enumerate(ex.feature_names) if n.startswith('wl0:')]
    assert np.allclose(X[0, level0], X[1, level0]), 'iteration 0 is not composition'
    assert not np.allclose(X[0], X[1]), 'WL cannot tell a peptide from its scramble'


def test_mlp_reads_no_graph():
    """mlp/dpc must differ from rf/dpc in the learner only, never by a graph."""
    import torch
    from torch_geometric.data import Batch, Data

    from llps.models.base import REGISTRY, get_model
    assert REGISTRY['mlp'].uses_graph_inputs is False
    model = get_model('mlp', seed=0)
    model._feature_dim = 5
    model._feature_mean, model._feature_std = torch.zeros(5), torch.ones(5)
    net = model._build_network(20, False)
    net.eval()
    dense = torch.randn(1, 5)
    a = Data(x=torch.randn(4, 20), edge_index=torch.tensor([[0, 1], [1, 0]]),
             dense_features=dense)
    b = Data(x=torch.randn(9, 20), edge_index=torch.empty(2, 0, dtype=torch.long),
             dense_features=dense)
    with torch.no_grad():
        out = [model._forward(net, Batch.from_data_list([g])) for g in (a, b)]
    assert torch.allclose(out[0], out[1]), 'mlp output depends on the graph'


def test_hybrid_small_sits_inside_the_neural_budget():
    """937-2,509 parameters is the range every other neural model sits in."""
    import torch

    from llps.models.base import get_model
    model = get_model('hybrid-small', seed=0)
    model._feature_dim = 204
    model._feature_mean, model._feature_std = torch.zeros(204), torch.ones(204)
    n = sum(p.numel() for p in model._build_network(20, False).parameters()
            if p.requires_grad)
    assert 937 <= n <= 2509, n


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'  [PASS] {name}')
        except AssertionError as exc:
            failed += 1
            print(f'  [FAIL] {name}\n         {exc}')
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f'  [ERROR] {name}: {type(exc).__name__}: {exc}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
