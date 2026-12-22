"""
2-layer GINE (edge-aware GIN; Xu et al., ICLR 2019; Hu et al., ICLR 2020) with
sum pooling. Sum aggregation is injective on multisets, so it can count local
patterns. Edge attributes are projected to the node width, as GINEConv requires.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.nn import GINEConv

from .blocks import (NodeEncoder, classifier_head, mlp, pool_graph,
                     pooling_multiplier)


class PeptideGINE(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 24, dropout: float = 0.4,
                 edge_dim: int = 3, is_index: bool = False, n_types: int = 21,
                 pooling: str = 'sum_mean', pos_dim: int = 0):
        super().__init__()
        self.dropout = dropout
        self.pooling = pooling
        self.encoder = NodeEncoder(in_dim, hidden_dim, is_index, n_types,
                                   pos_dim=pos_dim)
        self.edge_encoder = torch.nn.Linear(edge_dim, hidden_dim)
        self.conv1 = GINEConv(mlp(hidden_dim, hidden_dim), train_eps=True)
        self.conv2 = GINEConv(mlp(hidden_dim, hidden_dim), train_eps=True)
        width = hidden_dim * pooling_multiplier(pooling)
        self.classifier = classifier_head(width, dropout)

    def embed(self, x, edge_index, batch, edge_attr=None, pos_enc=None):
        h = self.encoder(x, pos_enc)
        if edge_attr is None:
            edge_attr = torch.zeros((edge_index.shape[1],
                                     self.edge_encoder.in_features),
                                    device=h.device)
        e = self.edge_encoder(edge_attr)
        h = F.relu(self.conv1(h, edge_index, edge_attr=e))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, edge_index, edge_attr=e))
        return pool_graph(h, batch, self.pooling)

    def forward(self, x, edge_index, batch, edge_attr=None, pos_enc=None):
        return self.classifier(
            self.embed(x, edge_index, batch, edge_attr, pos_enc)).squeeze(-1)

    @property
    def embedding_dim(self) -> int:
        return self.classifier[-1].in_features


if __name__ == '__main__':  # run as: python -m llps.nets.gine
    m = PeptideGINE(in_dim=7)
    print(m)
    print(f'Trainable parameters: '
          f'{sum(p.numel() for p in m.parameters() if p.requires_grad):,}')
