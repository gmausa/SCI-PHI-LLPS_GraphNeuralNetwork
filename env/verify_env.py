#!/usr/bin/env python
"""
Check that an llps-graph environment is built correctly and gives the expected
values. Run it after every build:

    python env/verify_env.py            # core checks and timing
    python env/verify_env.py --esm      # also the optional ESM-2 path (~30 MB download)

Exits 0 if every check passes. The timing is for information only.
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

REF = {
    'n_graphs': 259,
    'n_positive': 59,
    'n_negative': 200,
    'median_len': 11,
    'max_len': 100,
    'n_raw_links': 13,        # raw `Article link` values
    'n_sources': 13,          # canonical sources (scripts/audit_data.py)
    'gat_params': 10_657,     # 2-layer GAT, hid=24, heads=4, in_dim=7
    'feat_dim': 7,
}

_failures: list[str] = []
_warnings: list[str] = []


def check(name: str, got, want=None, ok: bool | None = None) -> None:
    """Record and print one check. Pass `ok` to override equality testing."""
    if ok is None:
        ok = (got == want)
    tag = 'PASS' if ok else 'FAIL'
    detail = f'{got}' if want is None else f'{got}  (expected {want})'
    print(f'  [{tag}] {name:<38} {detail}')
    if not ok:
        _failures.append(name)


def warn(msg: str) -> None:
    print(f'  [WARN] {msg}')
    _warnings.append(msg)


def section(title: str) -> None:
    print(f'\n{title}\n' + '-' * len(title))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--esm', action='store_true',
                    help='also verify the optional ESM-2 path (downloads a model)')
    args = ap.parse_args()

    # ---------------------------------------------------------------- platform
    section('Platform')
    print(f'  python       {platform.python_version()}  ({sys.executable})')
    print(f'  os           {platform.platform()}')
    print(f'  cpu          {platform.processor() or "unknown"}  '
          f'({os.cpu_count()} logical cores)')

    # ------------------------------------------------------------------ imports
    section('Package imports')
    try:
        import numpy, pandas, sklearn, scipy      # noqa: F401
        import torch, torch_geometric             # noqa: F401
        import shap, captum                       # noqa: F401
        import localcider                         # noqa: F401
    except Exception as exc:                      # pragma: no cover
        print(f'  [FAIL] import error: {exc!r}')
        print('\nEnvironment is incomplete. See env/README.md.')
        return 1

    for mod in (numpy, pandas, sklearn, scipy, torch, torch_geometric, shap, captum):
        print(f'  {mod.__name__:<16} {mod.__version__}')
    print(f'  {"localcider":<16} 0.1.21 (no __version__ attribute)')

    print(f'\n  torch CUDA build     : {torch.version.cuda or "none (CPU build)"}')
    print(f'  torch.cuda.available : {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'  cuda device          : {torch.cuda.get_device_name(0)}')
    print(f'  torch threads        : {torch.get_num_threads()}')

    # ------------------------------------------------------------------ dataset
    section('Dataset')
    from llps.data.graphs import FEATURE_DIM as FEAT_DIM, build_graphs
    from llps.data.loading import load_dataset

    data = load_dataset(split='all')
    graphs = build_graphs(data)
    lengths = sorted(g.num_nodes for g in graphs)
    n_pos = int(data.y.sum())
    raw_links = set(data.frame.loc[data.y == 1, 'Article link'])
    sources = {g for g, y in zip(data.groups, data.y) if y == 1}

    check('graphs loaded', len(graphs), REF['n_graphs'])
    check('positives', n_pos, REF['n_positive'])
    check('negatives', len(graphs) - n_pos, REF['n_negative'])
    check('median peptide length', lengths[len(lengths) // 2], REF['median_len'])
    check('max peptide length', lengths[-1], REF['max_len'])
    check('raw article links', len(raw_links), REF['n_raw_links'])
    check('canonical source groups', len(sources), REF['n_sources'])
    check('node feature dim', FEAT_DIM, REF['feat_dim'])

    g0 = graphs[0]
    check('graph has x / edge_index / y', True,
          ok=all(hasattr(g0, a) for a in ('x', 'edge_index', 'y')))
    check('graph carries group_id', True, ok=hasattr(g0, 'group_id'))
    check('no isolated-node graphs', 0,
          sum(1 for g in graphs if g.edge_index.numel() == 0))

    # -------------------------------------------------------------------- model
    section('Model')
    from llps.nets.gat import PeptideGAT, count_parameters

    model = PeptideGAT(in_dim=FEAT_DIM)
    check('trainable parameters', count_parameters(model), REF['gat_params'])

    # ------------------------------------------------------ batched fwd + bwd
    section('Batched forward / backward')
    from torch_geometric.loader import DataLoader
    import torch.nn.functional as F

    torch.manual_seed(0)
    loader = DataLoader(graphs, batch_size=32, shuffle=True)
    batch = next(iter(loader))

    check('batch collates string attrs', True,
          ok=isinstance(batch.sequence, list) and len(batch.sequence) == batch.num_graphs)

    logit = model(batch.x, batch.edge_index, batch.batch)
    check('logit shape matches y', tuple(logit.shape), tuple(batch.y.shape))

    pos_weight = torch.tensor([REF['n_negative'] / REF['n_positive']])
    loss = F.binary_cross_entropy_with_logits(logit, batch.y, pos_weight=pos_weight)
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    check('gradients flow (norm > 0)', f'{grad_norm:.4f}', ok=grad_norm > 0)

    model.eval()
    with torch.no_grad():
        _, att = model(batch.x, batch.edge_index, batch.batch, return_attention=True)
    ei1, alpha1 = att['layer1']
    n_self_loops = alpha1.shape[0] - batch.edge_index.shape[1]
    check('attention returned for both layers', sorted(att), ['layer1', 'layer2'])
    check('alpha rows == edges + self-loops', n_self_loops, batch.num_nodes)
    if n_self_loops != batch.num_nodes:
        warn('self-loop accounting differs from reference -- GATConv add_self_loops '
             'behaviour may have changed; explain.py aggregation must be re-checked.')

    # ------------------------------------------------------------- localCIDER
    section('localCIDER (kappa / Omega for the mandatory baseline)')
    from localcider.sequenceParameters import SequenceParameters

    # a charge-blocky sequence must score above its scramble
    blocky, scrambled = 'EEEEEEEEEEKKKKKKKKKK', 'EKEKEKEKEKEKEKEKEKEK'
    k_blocky = SequenceParameters(blocky).get_kappa()
    k_scram = SequenceParameters(scrambled).get_kappa()
    check('kappa separates blocky from scrambled',
          f'{k_blocky:.4f} vs {k_scram:.4f}', ok=k_blocky > k_scram + 0.5)

    # ------------------------------------------------------------------ timing
    section('Timing (for information only)')
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    model.train()
    n_epochs = 10
    t0 = time.perf_counter()
    for _ in range(n_epochs):
        for b in DataLoader(graphs, batch_size=32, shuffle=True):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(
                model(b.x, b.edge_index, b.batch), b.y, pos_weight=pos_weight
            ).backward()
            opt.step()
    epoch_s = (time.perf_counter() - t0) / n_epochs

    print(f'  fwd+bwd epoch (bs=32, 259 graphs) : {epoch_s * 1000:.1f} ms')

    # ------------------------------------------------------------- optional ESM
    if args.esm:
        section('ESM-2 (optional node features)')
        from llps.data.embeddings import embed_sequence, MODEL_NAME
        emb = embed_sequence('FGGGRGGFGGDRGG')
        print(f'  model {MODEL_NAME}')
        check('embedding shape', tuple(emb.shape), (14, 320))

    # ------------------------------------------------------------------ verdict
    section('Result')
    if _failures:
        print(f'  {len(_failures)} CHECK(S) FAILED: {", ".join(_failures)}. '
              'See env/README.md.')
        return 1
    print(f'  All checks passed ({len(_warnings)} warning(s)). Environment is '
          'equivalent to the reference.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
