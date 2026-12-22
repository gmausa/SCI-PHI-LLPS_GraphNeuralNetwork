"""
2-layer GATv2 (Brody, Alon & Yahav, ICLR 2022): dynamic attention, edge types
fed into attention scoring via ``edge_dim``, sum-based pooling.

``GATv2Conv`` adds self-loops, so returned attention has
``num_edges + num_nodes`` rows.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

from .blocks import NodeEncoder, classifier_head, pool_graph, pooling_multiplier


class PeptideGATv2(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 24, heads: int = 4,
                 dropout: float = 0.4, edge_dim: int = 3,
                 is_index: bool = False, n_types: int = 21,
                 pooling: str = 'sum_mean', pos_dim: int = 0):
        super().__init__()
        self.dropout = dropout
        self.pooling = pooling
        self.encoder = NodeEncoder(in_dim, hidden_dim, is_index, n_types,
                                   pos_dim=pos_dim)
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim, heads=heads,
                               dropout=dropout, edge_dim=edge_dim)
        self.conv2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=heads,
                               dropout=dropout, edge_dim=edge_dim)
        width = hidden_dim * heads * pooling_multiplier(pooling)
        self.classifier = classifier_head(width, dropout)

    def embed(self, x, edge_index, batch, edge_attr=None, pos_enc=None):
        """Graph-level embedding before the classifier (used by the hybrid model)."""
        h = self.encoder(x, pos_enc)
        h, (ei1, a1) = self.conv1(h, edge_index, edge_attr=edge_attr,
                                  return_attention_weights=True)
        h = F.dropout(F.elu(h), p=self.dropout, training=self.training)
        h, (ei2, a2) = self.conv2(h, edge_index, edge_attr=edge_attr,
                                  return_attention_weights=True)
        h = F.elu(h)
        self._attention = {'layer1': (ei1, a1), 'layer2': (ei2, a2)}
        return pool_graph(h, batch, self.pooling)

    def forward(self, x, edge_index, batch, edge_attr=None, pos_enc=None,
                return_attention: bool = False):
        pooled = self.embed(x, edge_index, batch, edge_attr, pos_enc)
        logit = self.classifier(pooled).squeeze(-1)
        if return_attention:
            return logit, self._attention
        return logit

    @property
    def embedding_dim(self) -> int:
        return self.classifier[-1].in_features


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':  # run as: python -m llps.nets.gatv2
    m = PeptideGATv2(in_dim=7)
    print(m)
    print(f'Trainable parameters: {count_parameters(m):,}')
