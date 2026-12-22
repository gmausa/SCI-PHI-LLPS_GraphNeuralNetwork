#!/usr/bin/env python
"""
Provenance and integrity audit of the dataset.

Checks the dataset's shape; that the twelve K7-Xn peptides map to one source
(the xlsx was corrected on 2026-09-23, and stale incremented links must still
collapse); that grouped CV keeps every family in one fold; that the independent
negatives are separable by composition and the scrambles are not; and that
localCIDER's -1.0 sentinel is class-correlated. ``--check-dois`` also queries
Crossref, where registration is not the same as correct provenance.

Run:
    python scripts/audit_data.py                 # offline structural checks
    python scripts/audit_data.py --check-dois    # + resolve DOIs via Crossref
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.data.loading import load_dataset  # noqa: E402
from llps.data.provenance import (K7_CANONICAL_SOURCE, K7_REAL_DOI,  # noqa: E402
                                  KNOWN_DOI_STATUS, canonical_source,
                                  resolve_doi)
from llps.data.splits import make_folds  # noqa: E402
from llps.progress import task, advance  # noqa: E402

EXPECT = {
    'n_rows': 259, 'n_positive': 59, 'n_negative': 200,
    'n_raw_article_links': 13, 'n_canonical_sources': 13,
    'n_k7_peptides': 12, 'n_scramble_negatives': 75,
    'min_len': 5, 'max_len': 100, 'median_len': 11,
}

_failures: list[str] = []


def check(name, got, want=None, ok=None):
    if ok is None:
        ok = (got == want)
    detail = f'{got}' if want is None else f'{got}  (expected {want})'
    print(f'  [{"PASS" if ok else "FAIL"}] {name:<48} {detail}')
    if not ok:
        _failures.append(name)


def section(title):
    print(f'\n{title}\n' + '-' * len(title))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check-dois', action='store_true',
                    help='resolve DOIs against Crossref (requires network)')
    ap.add_argument('--mailto',
                    help='contact address for Crossref\'s polite pool (less '
                         'rate-limiting)')
    args = ap.parse_args()

    data = load_dataset(split='all')
    df = data.frame

    section('1. Dataset shape')
    check('rows', len(df), EXPECT['n_rows'])
    check('positives', int(data.y.sum()), EXPECT['n_positive'])
    check('negatives', int((1 - data.y).sum()), EXPECT['n_negative'])
    check('no missing sequences', int(df['Sequence'].isna().sum()), 0)
    check('no duplicate sequences', int(df['Sequence'].duplicated().sum()), 0)
    lengths = df['Sequence'].str.len()
    check('min length', int(lengths.min()), EXPECT['min_len'])
    check('max length', int(lengths.max()), EXPECT['max_len'])
    check('median length', int(lengths.median()), EXPECT['median_len'])
    check('standard 20-aa alphabet only',
          sorted(set(''.join(df['Sequence'])) - set('ACDEFGHIKLMNPQRSTVWY')), [])
    check('no negative carries an article link',
          int(df.loc[data.y == 0, 'Article link'].notna().sum()), 0)
    check('every positive carries an article link',
          int(df.loc[data.y == 1, 'Article link'].isna().sum()), 0)

    section('2. Provenance -- one study, one `Article link`')
    pos = df[data.y == 1]
    check('raw article links', pos['Article link'].nunique(),
          EXPECT['n_raw_article_links'])
    check('canonical source groups', data.n_families,
          EXPECT['n_canonical_sources'])
    k7 = pos[pos['Peptide'].astype(str).str.startswith('K7')]
    check('K7-Xn peptides found', len(k7), EXPECT['n_k7_peptides'])
    k7_links = {str(a) for a in k7['Article link']}
    check('K7 raw links (corrected: all one link)', len(k7_links), 1)
    n_real = sum(K7_REAL_DOI in link for link in map(str, k7['Article link']))
    check('K7 rows carrying the real study DOI', f'{n_real}/{len(k7)}',
          ok=n_real == len(k7))
    k7_sources = {canonical_source(a) for a in k7['Article link']}
    check('K7 canonical sources (collapsed to one)', len(k7_sources), 1)
    check('K7 maps to the verified real DOI',
          k7_sources == {K7_CANONICAL_SOURCE}, ok=k7_sources == {K7_CANONICAL_SOURCE})

    # the corrected xlsx no longer exercises the collapse: test the old links
    legacy = {canonical_source(f'https://pubs.acs.org/doi/10.1021/'
                               f'acs.biomac.2c011{n}') for n in range(48, 60)}
    check('legacy incremented links still collapse', sorted(legacy),
          ok=legacy == {K7_CANONICAL_SOURCE})

    section('3. Grouped CV isolates every peptide family')
    worst = 0
    families = {g for g, y in zip(data.groups, data.y) if y == 1}
    with task('leakage check', total=2 * 20, transient=True) as progress:
        for protocol in ('loso', 'group_kfold'):
            for seed in range(20):
                advance(progress, suffix=protocol)
                folds = make_folds(data, protocol, seed=seed)
                fold_of = np.full(len(data), -1)
                for i, (_, te) in enumerate(folds):
                    fold_of[te] = i
                for src in families:
                    sel = (data.groups == src) & (data.y == 1)
                    worst = max(worst, len(set(fold_of[sel])))
    check('max folds any positive family spans (2 protocols x 20 seeds)', worst, 1)

    section('4. Two fused problems -- report metrics stratified')
    from sklearn.metrics import roc_auc_score
    check('scramble (composition-matched) negatives',
          int(data.is_scramble.sum()), EXPECT['n_scramble_negatives'])
    grk = np.array([sum(c in 'GRK' for c in s) / len(s) for s in data.sequences])
    masks = data.subset_masks()
    auc_ind = roc_auc_score(data.y[masks['independent']], grk[masks['independent']])
    auc_scr = roc_auc_score(data.y[masks['scramble']], grk[masks['scramble']])
    check('G+R+K fraction AUROC, independent (> 0.9)',
          f'{auc_ind:.3f}', ok=auc_ind > 0.9)
    check('G+R+K fraction AUROC, scrambles (< 0.7)',
          f'{auc_scr:.3f}', ok=auc_scr < 0.7)

    section('5. localCIDER -1.0 sentinel is class-correlated')
    try:
        from localcider.sequenceParameters import SequenceParameters
        for name, getter in (('kappa', 'get_kappa'), ('omega', 'get_Omega')):
            flags = np.array([np.isclose(getattr(SequenceParameters(s), getter)(), -1.0)
                              for s in data.sequences])
            p, n = flags[data.y == 1].mean(), flags[data.y == 0].mean()
            check(f'{name} undefined, positives vs negatives',
                  f'{p:.0%} vs {n:.0%} ({p / max(n, 1e-9):.1f}x)', ok=p > 2 * n)
    except ImportError:
        print('  [SKIP] localcider not installed')

    if args.check_dois:
        section('6. Crossref DOI registration (network; ???? = query failed)')
        unknown = []
        for doi, expected in KNOWN_DOI_STATUS.items():
            resolves, title = resolve_doi(doi, mailto=args.mailto)
            if resolves is None:
                unknown.append(doi)
                print(f'  [????] {doi}  {title}')
                continue
            check(f'{doi} registered={resolves}', resolves, expected)
            if resolves:
                print(f'         {title[:78]}')
        if unknown:
            print(f'  {len(unknown)} DOI(s) unchecked: re-run before concluding '
                  'anything about them')

    section('Result')
    if _failures:
        print(f'  {len(_failures)} CHECK(S) FAILED: {", ".join(_failures)}')
        return 1
    print('  All provenance and integrity checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
