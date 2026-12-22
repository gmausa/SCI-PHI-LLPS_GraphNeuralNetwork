"""
Peptide -> PyTorch Geometric graph.

Nodes are residues. ``edge_attr`` flags each edge's relations
(:data:`EDGE_TYPES`): backbone ``(i, i+1)``; patterning, between residues of
the same physicochemical class within ``window`` positions; and global, from
each residue to a virtual node when ``global_node`` is set. Backbone and
patterning can both be set on one edge. Edge-aware convolutions (GINEConv,
GATv2Conv with ``edge_dim``, RGCNConv) read the flags; plain GCN/GAT ignore them.

Options, each off by default so it can be measured on its own:

``global_node``
    A virtual node adjacent to every residue. A 2-layer network with edges of
    at most 3 positions sees roughly i-6..i+6, so whole-chain statistics such
    as kappa are otherwise out of its reach.
``polar_class``
    N/Q/S/T also form patterning contacts. Aliphatics (G/A/V/L/I/M/P/C) never do.
``edge_mode``
    Structural ablation, see :func:`rewire_edges`.

Node features come from :mod:`llps.data.node_features`, and chain position is
carried separately in ``pos_enc``. Construction reads one sequence at a time,
so it is safe to do once, before splitting.
"""
from __future__ import annotations

import zlib

import numpy as np
import torch
from torch_geometric.data import Data

from .node_features import (FORMAL_CHARGE, IS_AROMATIC,  # noqa: F401
                            IS_POLAR, get_node_featurizer)

#: Columns of ``edge_attr``. The global column is always present, so
#: ``edge_dim`` is constant whether or not a global node is built.
EDGE_TYPES = ('backbone', 'patterning', 'global')
EDGE_DIM = len(EDGE_TYPES)

#: Embedding index of the virtual node under the ``learned`` node features.
GLOBAL_NODE_INDEX = 20

#: Structural ablation modes, see :func:`rewire_edges`.
EDGE_MODES = ('real', 'backbone-only', 'random', 'random-by-length', 'none')

#: Base seed of the random edge modes, combined with a hash of the sequence (or
#: the length) so a peptide's rewiring is the same in every fold. The
#: 1,000,000th prime, chosen to encode nothing about the data.
REWIRE_SEED = 15_485_863

#: Columns of ``data.pos_enc``.
POSITIONAL_DIMS = ('fractional', 'terminus_proximity')
POSITIONAL_DIM = len(POSITIONAL_DIMS)

#: Width of the ``descriptors`` node features (used by env/verify_env.py).
FEATURE_DIM = 7


#: Class that gets no patterning edges: neutral, non-aromatic, non-polar.
_UNCLASSED = ('neu', False, False)


def _residue_class(residue: str, polar_class: bool = False
                   ) -> tuple[str, bool, bool]:
    """(charge sign, is_aromatic, is_polar), which decides patterning edges."""
    charge_value = FORMAL_CHARGE[residue]
    charge = ('pos' if charge_value > 0.5
              else ('neg' if charge_value < -0.5 else 'neu'))
    return (charge, IS_AROMATIC[residue] > 0.5,
            bool(polar_class and IS_POLAR[residue] > 0.5))


def positional_encoding(n: int) -> torch.Tensor:
    """
    Per-residue chain position, ``(n, 2)``: ``i / (n - 1)`` (0 at the
    N-terminus, 1 at the C-terminus) and ``min(i, n-1-i)`` scaled to 1 at the
    centre. Normalised by length, so comparable across peptide lengths.
    """
    if n < 2:
        return torch.zeros((n, POSITIONAL_DIM), dtype=torch.float)
    idx = torch.arange(n, dtype=torch.float)
    fractional = idx / (n - 1)
    terminus = torch.minimum(idx, (n - 1) - idx) / ((n - 1) / 2.0)
    return torch.stack([fractional, terminus], dim=1)


def rewire_edges(pairs: list, attrs: list, n_nodes: int, seq: str,
                 mode: str, rewire_seed: int = REWIRE_SEED) -> tuple[list, list]:
    """
    Structural ablation: keep the nodes, change the edges.

    ``real``              the constructed graph
    ``backbone-only``     patterning edges dropped
    ``random``            same edge count and type labels, endpoints drawn
                          with a seed taken from the sequence, so a peptide
                          and its scramble get different graphs
    ``random-by-length``  ``n - 1`` edges seeded from the length alone, so
                          every peptide of a length gets the same graph
    ``none``              no edges

    With ``random-by-length`` or ``none`` a model cannot see residue order.
    """
    if mode == 'real':
        return pairs, attrs
    if mode == 'none':
        return [], []
    if mode == 'backbone-only':
        keep_pairs, keep_attrs = [], []
        for pair, attr in zip(pairs, attrs):
            if attr[0] > 0.5:                 # backbone flag set
                keep_pairs.append(pair)
                # an edge that was both becomes backbone only
                keep_attrs.append([attr[0]] + [0.0] * (EDGE_DIM - 1))
        return keep_pairs, keep_attrs
    if mode not in ('random', 'random-by-length'):
        raise ValueError(f'unknown edge_mode {mode!r}; expected {EDGE_MODES}')
    if n_nodes < 2:
        return [], []

    if mode == 'random':
        if not pairs:
            return [], []
        rng = np.random.default_rng(
            rewire_seed + (zlib.crc32(seq.encode()) & 0xFFFFFFFF))
        undirected = [(i, j) for (i, j) in pairs if i < j]
        budget = [attrs[pairs.index(p)] for p in undirected]
    else:                                     # random-by-length
        rng = np.random.default_rng(rewire_seed + 1_000_003 * n_nodes)
        budget = [[1.0] + [0.0] * (EDGE_DIM - 1)] * (n_nodes - 1)

    seen: dict[tuple[int, int], list[float]] = {}
    for attr in budget:
        for _attempt in range(20):
            i, j = rng.choice(n_nodes, 2, replace=False)
            key = (int(min(i, j)), int(max(i, j)))
            if key not in seen:
                seen[key] = list(attr)
                break
    out_pairs, out_attrs = [], []
    for (i, j), attr in sorted(seen.items()):
        out_pairs += [(i, j), (j, i)]
        out_attrs += [attr, attr]
    return out_pairs, out_attrs


def sequence_to_graph(seq: str, label: int | None = None, window: int = 3,
                      featurizer=None, global_node: bool = False,
                      polar_class: bool = False,
                      edge_mode: str = 'real',
                      rewire_seed: int = REWIRE_SEED) -> Data:
    """
    One peptide as a PyG ``Data``: ``x`` (n, d), ``edge_index`` (2, E),
    ``edge_attr`` (E, 3) and ``pos_enc`` (n, 2). Global-node edges are added
    after the ``edge_mode`` ablation, so they survive it.
    """
    featurizer = featurizer or get_node_featurizer('descriptors')
    n = len(seq)

    features = featurizer.encode(seq)
    x = (torch.tensor(features, dtype=torch.long) if featurizer.is_index
         else torch.tensor(features, dtype=torch.float))

    # relation flags per ordered pair; both may be set on the same edge
    flags: dict[tuple[int, int], list[float]] = {}

    def mark(i: int, j: int, column: int) -> None:
        for pair in ((i, j), (j, i)):                 # undirected
            flags.setdefault(pair, [0.0] * EDGE_DIM)[column] = 1.0

    for i in range(n - 1):
        mark(i, i + 1, 0)                             # backbone
    for i in range(n):
        for j in range(i + 1, min(i + 1 + window, n)):
            ci = _residue_class(seq[i], polar_class)
            cj = _residue_class(seq[j], polar_class)
            if ci == cj and ci != _UNCLASSED:
                mark(i, j, 1)                         # patterning

    pairs = sorted(flags)
    attrs = [flags[p] for p in pairs]
    pairs, attrs = rewire_edges(pairs, attrs, n, seq, edge_mode, rewire_seed)

    if global_node:                    # added after the ablation, deliberately
        global_flags: dict = {}
        for i in range(n):
            for pair in ((i, n), (n, i)):
                global_flags.setdefault(pair, [0.0] * EDGE_DIM)[2] = 1.0
        for pair in sorted(global_flags):
            pairs.append(pair)
            attrs.append(global_flags[pair])

    if pairs:
        edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(attrs, dtype=torch.float)
    else:                              # no edges: single residue, or ablated
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_DIM), dtype=torch.float)

    pos_enc = positional_encoding(n)
    if global_node:
        # the virtual node: zero features and position, or a reserved index
        virtual_x = (torch.full((1, x.shape[1]), GLOBAL_NODE_INDEX,
                                dtype=torch.long) if featurizer.is_index
                     else torch.zeros((1, x.shape[1]), dtype=torch.float))
        x = torch.cat([x, virtual_x], dim=0)
        pos_enc = torch.cat(
            [pos_enc, torch.zeros((1, POSITIONAL_DIM))], dim=0)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.pos_enc = pos_enc
    data.has_global_node = bool(global_node)
    if label is not None:
        data.y = torch.tensor([float(label)])
    data.sequence = seq
    return data


def build_graphs(dataset, window: int = 3,
                 node_features: str = 'descriptors',
                 global_node: bool = False,
                 polar_class: bool = False,
                 edge_mode: str = 'real',
                 rewire_seed: int = REWIRE_SEED) -> list[Data]:
    """
    One graph per peptide, carrying ``group_id``, ``article_link`` and
    ``peptide``. Missing values are stored as '': assigning None to a PyG
    attribute deletes it and breaks batch collation.
    """
    featurizer = get_node_featurizer(node_features)
    graphs = []
    for i, (seq, label) in enumerate(zip(dataset.sequences, dataset.y)):
        g = sequence_to_graph(seq, label=int(label), window=window,
                              featurizer=featurizer, global_node=global_node,
                              polar_class=polar_class, edge_mode=edge_mode,
                              rewire_seed=rewire_seed)
        g.group_id = str(dataset.groups[i])
        row = dataset.frame.iloc[i]
        link = row.get('Article link')
        g.article_link = str(link) if link is not None and str(link) != 'nan' else ''
        g.peptide = str(row.get('Peptide', ''))
        graphs.append(g)
    return graphs


def edge_type_counts(graphs) -> dict[str, int]:
    """Backbone / patterning / both counts across a graph list, for diagnostics."""
    attrs = torch.cat([g.edge_attr for g in graphs]) if graphs else torch.zeros((0, 2))
    backbone = attrs[:, 0] > 0.5
    patterning = attrs[:, 1] > 0.5
    return {'backbone_only': int((backbone & ~patterning).sum()),
            'patterning_only': int((~backbone & patterning).sum()),
            'both': int((backbone & patterning).sum()),
            'total': int(attrs.shape[0])}
