"""
The held-out test set: generated once from a fixed seed, never trained on.

Model selection runs on the development split only, and the test split is
scored once, at the end. Rules:

1. Split by source family, never by peptide, so near-duplicates cannot straddle
   the boundary.
2. Only families with scramble negatives are eligible, so the test split can be
   scored on the ``scramble`` subset.
3. One family is drawn per size stratum with a fixed seed.
4. Independent negatives are sampled in proportion.

The split itself stays local. The committed manifest holds enough (seed, rule,
dataset fingerprint, checksum) to regenerate and verify it without naming any
peptide.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np

from ..config import DATA_DIR

#: The split. Not committed: it names the held-out peptides.
HOLDOUT_PATH = os.path.join(DATA_DIR, 'holdout_split.json')

#: Committed. Verifies a regenerated split without identifying its peptides.
MANIFEST_PATH = os.path.join(DATA_DIR, 'holdout_manifest.json')

DEFAULT_TEST_FRACTION = 0.22
DEFAULT_N_STRATA = 3
#: Changing this invalidates every result measured against the current split.
DEFAULT_SEED = 20260831


@dataclass(frozen=True)
class HoldoutSplit:
    test_sequences: frozenset[str]
    test_families: tuple[str, ...]
    fingerprint: str
    metadata: dict

    def mask(self, sequences: list[str]) -> np.ndarray:
        """Boolean mask, True where a sequence belongs to the test split."""
        return np.array([s in self.test_sequences for s in sequences], dtype=bool)

    def checksum(self) -> str:
        """Hash of the held-out sequences: identifies the split without revealing it."""
        payload = '\n'.join(sorted(self.test_sequences))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def manifest(self) -> dict:
        """Non-revealing record, safe to commit. See :data:`MANIFEST_PATH`."""
        return {
            '_comment': (
                'Verification manifest for the held-out test set. The split '
                'itself is deliberately NOT committed -- publishing which '
                'peptides are held out would end its blindness. This file '
                'records enough to confirm a regenerated split is identical '
                '(seed + rule + checksum) without naming any peptide. '
                'Regenerate with: python scripts/make_holdout.py'),
            'seed': self.metadata['seed'],
            'rule': self.metadata['rule'],
            'n_strata': self.metadata['n_strata'],
            'requested_test_fraction': self.metadata['requested_test_fraction'],
            'dataset_fingerprint': self.fingerprint,
            'split_checksum': self.checksum(),
            'counts': {
                'test': {k: v for k, v in self.metadata['test'].items()},
                'development': dict(self.metadata['development']),
                'n_test_families': len(self.test_families),
            },
        }


def dataset_fingerprint(sequences: list[str], y: np.ndarray) -> str:
    """Hash of the dataset, so a changed xlsx is detected rather than silently re-split."""
    payload = '\n'.join(f'{s}\t{int(label)}'
                        for s, label in sorted(zip(sequences, y)))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _family_table(data) -> dict[str, dict]:
    families: dict[str, dict] = {}
    for group, label, scramble in zip(data.groups, data.y, data.is_scramble):
        if str(group).startswith('synthetic_neg_'):
            continue
        entry = families.setdefault(group, {'positives': 0, 'scrambles': 0})
        entry['positives'] += int(label == 1)
        entry['scrambles'] += int(scramble)
    return families


def generate(data, test_fraction: float = DEFAULT_TEST_FRACTION,
             n_strata: int = DEFAULT_N_STRATA,
             seed: int = DEFAULT_SEED) -> HoldoutSplit:
    """Choose the held-out families and sequences (rules in the module docstring)."""
    rng = np.random.default_rng(seed)
    families = _family_table(data)

    # Rule 2: only families that contribute scramble negatives are eligible.
    eligible = sorted((f for f, e in families.items() if e['scrambles'] > 0),
                      key=lambda f: (-families[f]['positives'], str(f)))
    if len(eligible) < n_strata:
        raise ValueError(f'only {len(eligible)} eligible families for '
                         f'{n_strata} strata')

    # Rule 3: one family drawn per size stratum.
    strata = [list(s) for s in np.array_split(np.array(eligible, dtype=object),
                                              n_strata)]
    chosen = [str(rng.choice(np.array(s, dtype=object))) for s in strata]

    n_positives = int(data.y.sum())
    picked_positives = sum(families[f]['positives'] for f in chosen)
    achieved = picked_positives / n_positives

    # Rule 4: proportional share of the independent negatives.
    sequences = np.array(data.sequences, dtype=object)
    independent = np.array([str(g).startswith('synthetic_neg_')
                            for g in data.groups])
    independent_idx = np.where(independent)[0]
    n_take = int(round(achieved * len(independent_idx)))
    taken = rng.permutation(independent_idx)[:n_take]

    in_family = np.isin(np.array([str(g) for g in data.groups]),
                        [str(c) for c in chosen])
    test_idx = np.union1d(np.where(in_family)[0], taken)
    test_sequences = frozenset(sequences[test_idx].tolist())

    metadata = {
        'rule': ('one family per size stratum among families that contribute '
                 'scramble negatives; independent negatives sampled '
                 'proportionally'),
        'seed': seed,
        'requested_test_fraction': test_fraction,
        'n_strata': n_strata,
        'eligible_families': len(eligible),
        'test': {
            'n_peptides': int(len(test_idx)),
            'n_positives': int(data.y[test_idx].sum()),
            'n_scrambles': int(data.is_scramble[test_idx].sum()),
            'n_independent': int(len(taken)),
            'positive_fraction_of_all': round(achieved, 4),
        },
        'development': {
            'n_peptides': int(len(data) - len(test_idx)),
            'n_positives': int(n_positives - picked_positives),
            'n_families': int(len(families) - len(chosen)),
        },
    }
    return HoldoutSplit(test_sequences=test_sequences,
                        test_families=tuple(str(c) for c in chosen),
                        fingerprint=dataset_fingerprint(data.sequences, data.y),
                        metadata=metadata)


def save(split: HoldoutSplit, path: str = HOLDOUT_PATH,
         overwrite: bool = False, write_manifest: bool = True) -> str:
    """Write the split and its manifest. Refuses to overwrite unless asked."""
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(
            f'{path} already exists. Regenerating the holdout invalidates '
            'every result measured against it. Pass overwrite=True (or '
            '--force) only if you intend that.')
    payload = {
        '_comment': ('Held-out test set. Generated by '
                     'scripts/make_holdout.py; do not edit by hand. NOT '
                     'tracked in git -- it names the held-out peptides. '
                     'Regenerate it deterministically from the seed recorded '
                     'in data/holdout_manifest.json.'),
        'fingerprint': split.fingerprint,
        'split_checksum': split.checksum(),
        'test_families': list(split.test_families),
        'metadata': split.metadata,
        'test_sequences': sorted(split.test_sequences),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(payload, fh, indent=2)

    if write_manifest:
        with open(MANIFEST_PATH, 'w') as fh:
            json.dump(split.manifest(), fh, indent=2)
    return path


def load_manifest(path: str = MANIFEST_PATH) -> dict | None:
    """The committed verification manifest, or None if absent."""
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def check_against_manifest(split: HoldoutSplit,
                           manifest: dict | None = None) -> tuple[bool, str]:
    """Confirm a regenerated split matches the committed manifest. Returns (ok, message)."""
    manifest = manifest if manifest is not None else load_manifest()
    if manifest is None:
        return False, ('no manifest at data/holdout_manifest.json -- cannot '
                       'verify that this split matches the one results were '
                       'measured against')
    problems = []
    if manifest.get('dataset_fingerprint') != split.fingerprint:
        problems.append(
            f'dataset fingerprint {split.fingerprint} != manifest '
            f'{manifest.get("dataset_fingerprint")} (the xlsx changed)')
    if manifest.get('split_checksum') != split.checksum():
        problems.append(
            f'split checksum {split.checksum()} != manifest '
            f'{manifest.get("split_checksum")} (different peptides held out)')
    if manifest.get('seed') != split.metadata.get('seed'):
        problems.append(f'seed {split.metadata.get("seed")} != manifest '
                        f'{manifest.get("seed")}')
    if problems:
        return False, '; '.join(problems)
    return True, (f'split matches the committed manifest '
                  f'(checksum {split.checksum()})')


def load(path: str = HOLDOUT_PATH) -> HoldoutSplit:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} not found. Generate it once with:\n'
            '    python scripts/make_holdout.py')
    with open(path) as fh:
        payload = json.load(fh)
    return HoldoutSplit(
        test_sequences=frozenset(payload['test_sequences']),
        test_families=tuple(payload['test_families']),
        fingerprint=payload['fingerprint'],
        metadata=payload['metadata'],
    )


def exists(path: str = HOLDOUT_PATH) -> bool:
    return os.path.exists(path)


def verify(split: HoldoutSplit, sequences: list[str], y: np.ndarray) -> None:
    """Raise if the dataset has changed since the split was generated."""
    current = dataset_fingerprint(sequences, y)
    if current != split.fingerprint:
        raise RuntimeError(
            f'dataset fingerprint mismatch: split was generated against '
            f'{split.fingerprint}, dataset is now {current}. The train/test '
            'boundary is no longer trustworthy -- investigate before using '
            'any result.')
