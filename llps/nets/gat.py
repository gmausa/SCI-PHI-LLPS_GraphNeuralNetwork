"""
Original 2-layer GAT (static attention, mean+max pooling), kept for comparison.

``GATConv`` adds self-loops, so returned attention has ``num_edges + num_nodes``
rows.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool


class PeptideGAT(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 24, heads: int = 4,
                 dropout: float = 0.4):
        super().__init__()
        self.dropout = dropout
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads,
                            dropout=dropout)
        self.classifier = torch.nn.Linear(hidden_dim * heads * 2, 1)

    def forward(self, x, edge_index, batch, return_attention: bool = False):
        x1, (ei1, alpha1) = self.gat1(x, edge_index, return_attention_weights=True)
        x1 = F.elu(x1)
        x1 = F.dropout(x1, p=self.dropout, training=self.training)

        x2, (ei2, alpha2) = self.gat2(x1, edge_index, return_attention_weights=True)
        x2 = F.elu(x2)

        pooled = torch.cat([global_mean_pool(x2, batch),
                            global_max_pool(x2, batch)], dim=1)
        logit = self.classifier(pooled).squeeze(-1)

        if return_attention:
            return logit, {'layer1': (ei1, alpha1), 'layer2': (ei2, alpha2)}
        return logit


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    m = PeptideGAT(in_dim=7)
    print(m)
    print(f'Trainable parameters: {count_parameters(m):,}')
