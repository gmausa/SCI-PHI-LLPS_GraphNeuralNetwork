"""
1-D convolution over the residue sequence: the order-sensitive baseline that is
not a graph.

Width-2 and width-3 kernels count local ordered patterns with learned
templates, close to a learned version of dipeptide composition. It takes the
graph models' ``Data`` objects and ignores ``edge_index``, so node features,
folds, early stopping and parameter budget match. Padding is masked out of the
readout. Not compatible with ``--global-node``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch

from .blocks import NodeEncoder, classifier_head


class PeptideCNN(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 16, dropout: float = 0.4,
                 kernel_sizes: tuple[int, ...] = (2, 3),
                 is_index: bool = False, n_types: int = 21,
                 pos_dim: int = 0, **_ignored):
        super().__init__()
        self.dropout = dropout
        self.encoder = NodeEncoder(in_dim, hidden_dim, is_index, n_types,
                                   pos_dim=pos_dim)
        self.convs = torch.nn.ModuleList([
            torch.nn.Conv1d(hidden_dim, hidden_dim, k, padding=k // 2)
            for k in kernel_sizes
        ])
        width = hidden_dim * len(kernel_sizes) * 2      # sum + mean readout
        self.classifier = classifier_head(width, dropout)

    def embed(self, x, edge_index, batch, edge_attr=None, pos_enc=None):
        h = self.encoder(x, pos_enc)                     # (N, hidden)
        dense, mask = to_dense_batch(h, batch)           # (B, L, hidden)
        signal = dense.transpose(1, 2)                   # (B, hidden, L)
        keep = mask.unsqueeze(1).float()                 # (B, 1, L)

        pooled = []
        for conv in self.convs:
            out = F.relu(conv(signal))[..., :signal.shape[-1]]
            out = F.dropout(out, p=self.dropout, training=self.training)
            out = out * keep                             # padding contributes 0
            total = out.sum(dim=2)
            lengths = keep.sum(dim=2).clamp(min=1.0)
            pooled += [total, total / lengths]           # sum and mean
        return torch.cat(pooled, dim=1)

    def forward(self, x, edge_index, batch, edge_attr=None, pos_enc=None):
        return self.classifier(
            self.embed(x, edge_index, batch, edge_attr, pos_enc)).squeeze(-1)

    @property
    def embedding_dim(self) -> int:
        return self.classifier[-1].in_features


if __name__ == '__main__':  # run as: python -m llps.nets.cnn
    m = PeptideCNN(in_dim=7)
    print(m)
    print(f'Trainable parameters: '
          f'{sum(p.numel() for p in m.parameters() if p.requires_grad):,}')
