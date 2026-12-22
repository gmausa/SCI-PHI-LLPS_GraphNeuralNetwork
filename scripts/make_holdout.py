#!/usr/bin/env python
"""
Generate the held-out test set (rules in ``llps/data/holdout.py``).

The split stays local. ``data/holdout_manifest.json`` is committed: on a fresh
clone this script regenerates the split from the recorded seed and checks it
against the manifest's checksum.

Usage:
    python scripts/make_holdout.py            # (re)generate from the manifest
    python scripts/make_holdout.py --show     # inspect + verify the local split
    python scripts/make_holdout.py --force    # replace it; INVALIDATES results
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llps.data import holdout as H  # noqa: E402
from llps.data.loading import load_dataset  # noqa: E402


def _describe(split: H.HoldoutSplit, reveal: bool = True) -> None:
    meta = split.metadata
    print(f'\nfingerprint {split.fingerprint}, checksum {split.checksum()}, '
          f'seed {meta["seed"]}')

    test, dev = meta['test'], meta['development']
    print(f'\n{"":<14}{"peptides":>9}{"positives":>11}{"scrambles":>11}'
          f'{"independent":>13}{"families":>10}')
    print('  ' + '-' * 66)
    print(f'  {"TEST":<12}{test["n_peptides"]:>9}{test["n_positives"]:>11}'
          f'{test["n_scrambles"]:>11}{test["n_independent"]:>13}'
          f'{len(split.test_families):>10}')
    print(f'  {"development":<12}{dev["n_peptides"]:>9}{dev["n_positives"]:>11}'
          f'{"":>11}{"":>13}{dev["n_families"]:>10}')
    print(f'  test holds {test["positive_fraction_of_all"]:.0%} of all positives')

    if reveal:
        print(f'held-out families: {", ".join(split.test_families)}')


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--show', action='store_true',
                   help='print the existing split and exit')
    p.add_argument('--force', action='store_true',
                   help='regenerate, overwriting the existing split')
    p.add_argument('--seed', type=int, default=H.DEFAULT_SEED)
    p.add_argument('--test-fraction', type=float, default=H.DEFAULT_TEST_FRACTION)
    p.add_argument('--strata', type=int, default=H.DEFAULT_N_STRATA)
    p.add_argument('--hide-families', action='store_true',
                   help='omit held-out family names from the output')
    args = p.parse_args()

    if args.show:
        if not H.exists():
            print('No local holdout split yet; run without --show to '
                  'regenerate it from the manifest.')
            return 1
        split = H.load()
        print(f'local holdout: {H.HOLDOUT_PATH}')
        _describe(split, reveal=not args.hide_families)
        data = load_dataset(split='all')
        try:
            H.verify(split, data.sequences, data.y)
            print('\n[OK] dataset fingerprint matches the split')
        except RuntimeError as exc:
            print(f'\n[FAIL] {exc}')
            return 1
        ok, message = H.check_against_manifest(split)
        print(f'[{"OK" if ok else "FAIL"}] {message}')
        return 0 if ok else 1

    if H.exists() and not args.force:
        print(f'A holdout split already exists at {H.HOLDOUT_PATH}. Use --show '
              'to inspect it; --force replaces it and invalidates every result '
              'measured against it.')
        return 1

    data = load_dataset(split='all')
    print(data.describe())

    manifest = H.load_manifest()
    seed = args.seed
    if manifest is not None and args.seed == H.DEFAULT_SEED:
        seed = manifest['seed']                  # reproduce the committed split
        print(f'reproducing the committed split, seed {seed}')

    split = H.generate(data, test_fraction=args.test_fraction,
                       n_strata=args.strata, seed=seed)
    _describe(split, reveal=not args.hide_families)

    if manifest is not None:
        ok, message = H.check_against_manifest(split, manifest)
        print(f'\n[{"OK" if ok else "FAIL"}] {message}')
        if not ok:
            print('The regenerated split differs from the one the results were '
                  'measured against. Do not proceed until you know why.')
            return 1

    path = H.save(split, overwrite=args.force)
    print(f'\nwrote {path} (gitignored) and {H.MANIFEST_PATH} (commit this)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
