"""Paths, constants, and reproducibility metadata."""
from __future__ import annotations

import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, 'data')
RESULTS_DIR = os.path.join(REPO_ROOT, 'results')
XLSX_PATH = os.path.join(DATA_DIR, 'LLPS_peptides (positive, negative).xlsx')

AA_ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'

#: localCIDER returns this when kappa/Omega are undefined. It is NOT a value.
LOCALCIDER_UNDEFINED = -1.0

DEFAULT_SEED = 0


def git_commit() -> str | None:
    """Short SHA of the current commit, or None outside a git checkout."""
    try:
        out = subprocess.run(['git', '-C', REPO_ROOT, 'rev-parse', '--short', 'HEAD'],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def environment_manifest() -> dict:
    """Version fingerprint recorded alongside every result, for reproducibility."""
    manifest = {'python': sys.version.split()[0], 'git_commit': git_commit()}
    for mod in ('numpy', 'pandas', 'sklearn', 'torch', 'torch_geometric', 'shap'):
        try:
            manifest[mod] = __import__(mod).__version__
        except Exception:
            manifest[mod] = None
    return manifest
