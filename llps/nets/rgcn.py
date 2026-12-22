"""
Relational GCN over the peptide graph's discrete edge relations.

``edge_attr`` takes few combinations: backbone, patterning, both, and global.
RGCN gives each its own weight matrix, which makes their weights inspectable
(:meth:`PeptideRGCN.relation_importance`). Basis decomposition (Schlichtkrull
et al., ESWC 2018) with ``num_bases=2`` keeps it within the GINE budget.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv

from ..data.graphs import EDGE_TYPES
from .blocks import NodeEncoder, classifier_head, pool_graph, pooling_multiplier

#: Distinct relations the network models, in the order it indexes them.
RELATIONS = ('backbone', 'patterning', 'backbone_and_patterning', 'global')
NUM_RELATIONS = len(RELATIONS)

_BACKBONE = EDGE_TYPES.index('backbone')
_PATTERNING = EDGE_TYPES.index('patterning')
_GLOBAL = EDGE_TYPES.index('global')


def relation_type(edge_attr: torch.Tensor) -> torch.Tensor:
    """One relation per edge; backbone-and-patterning is a relation of its own."""
    backbone = edge_attr[:, _BACKBONE] > 0.5
    patterning = edge_attr[:, _PATTERNING] > 0.5
    is_global = edge_attr[:, _GLOBAL] > 0.5

    kind = torch.zeros(edge_attr.shape[0], dtype=torch.long,
                       device=edge_attr.device)
    kind[patterning & ~backbone] = RELATIONS.index('patterning')
    kind[patterning & backbone] = RELATIONS.index('backbone_and_patterning')
    kind[is_global] = RELATIONS.index('global')
    return kind


class PeptideRGCN(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 16, dropout: float = 0.4,
                 edge_dim: int = 3, is_index: bool = False, n_types: int = 21,
                 pooling: str = 'sum_mean', pos_dim: int = 0,
                 num_bases: int = 2):
        super().__init__()
        self.dropout = dropout
        self.pooling = pooling
        self.encoder = NodeEncoder(in_dim, hidden_dim, is_index, n_types,
                                   pos_dim=pos_dim)
        self.conv1 = RGCNConv(hidden_dim, hidden_dim,
                              num_relations=NUM_RELATIONS, num_bases=num_bases)
        self.conv2 = RGCNConv(hidden_dim, hidden_dim,
                              num_relations=NUM_RELATIONS, num_bases=num_bases)
        width = hidden_dim * pooling_multiplier(pooling)
        self.classifier = classifier_head(width, dropout)

    def embed(self, x, edge_index, batch, edge_attr=None, pos_enc=None):
        h = self.encoder(x, pos_enc)
        if edge_attr is None:                 # treat everything as backbone
            kind = torch.zeros(edge_index.shape[1], dtype=torch.long,
                               device=h.device)
        else:
            kind = relation_type(edge_attr)
        h = F.relu(self.conv1(h, edge_index, kind))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, edge_index, kind))
        return pool_graph(h, batch, self.pooling)

    def forward(self, x, edge_index, batch, edge_attr=None, pos_enc=None):
        return self.classifier(
            self.embed(x, edge_index, batch, edge_attr, pos_enc)).squeeze(-1)

    @property
    def embedding_dim(self) -> int:
        return self.classifier[-1].in_features

    def relation_importance(self) -> dict[str, float]:
        """Frobenius norm of each relation's effective layer-1 weight."""
        with torch.no_grad():
            weight = self.conv1.weight          # (num_bases, in, out)
            comp = getattr(self.conv1, 'comp', None)
            effective = (torch.einsum('rb,bio->rio', comp, weight)
                         if comp is not None else weight)
            return {name: float(effective[i].norm())
                    for i, name in enumerate(RELATIONS)}


if __name__ == '__main__':  # run as: python -m llps.nets.rgcn
    m = PeptideRGCN(in_dim=7)
    print(m)
    print(f'Trainable parameters: '
          f'{sum(p.numel() for p in m.parameters() if p.requires_grad):,}')
