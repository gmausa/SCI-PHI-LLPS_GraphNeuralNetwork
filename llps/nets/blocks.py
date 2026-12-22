"""
Shared building blocks for the peptide networks.

``NodeEncoder`` projects ``x`` to the hidden width, or embeds residue indices
for the ``learned`` node features. Chain position, when on, is added rather
than concatenated, so the hidden width stays fixed.

``pool_graph`` defaults to sum plus mean: sum keeps counts of local patterns
(as dipeptide composition does, and as GIN assumes; Xu et al., ICLR 2019),
which mean and max pooling discard.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool


class NodeEncoder(torch.nn.Module):
    """Linear projection, or an embedding table when features are indices."""

    def __init__(self, in_dim: int, hidden_dim: int, is_index: bool = False,
                 n_types: int = 21, pos_dim: int = 0):
        super().__init__()
        self.is_index = is_index
        # 21 types: index 20 is the virtual global node
        if is_index:
            self.embedding = torch.nn.Embedding(n_types, hidden_dim)
        else:
            self.project = torch.nn.Linear(in_dim, hidden_dim)
        self.pos_project = (torch.nn.Linear(pos_dim, hidden_dim, bias=False)
                            if pos_dim else None)

    def forward(self, x, pos_enc=None):
        h = (self.embedding(x.view(-1).long()) if self.is_index
             else self.project(x))
        if self.pos_project is not None and pos_enc is not None:
            h = h + self.pos_project(pos_enc)
        return h

    def learned_table(self) -> torch.Tensor | None:
        """The fitted rows of the 20 residues only, or None if unused."""
        if not self.is_index:
            return None
        return self.embedding.weight.detach()[:20]


def pool_graph(x, batch, mode: str = 'sum_mean'):
    """Graph-level readout. Returns (batch_size, x_dim * n_components)."""
    parts = {
        'sum_mean': lambda: [global_add_pool(x, batch), global_mean_pool(x, batch)],
        'sum': lambda: [global_add_pool(x, batch)],
        'mean_max': lambda: [global_mean_pool(x, batch), global_max_pool(x, batch)],
    }
    if mode not in parts:
        raise ValueError(f'unknown pooling {mode!r}; expected {sorted(parts)}')
    return torch.cat(parts[mode](), dim=1)


def pooling_multiplier(mode: str) -> int:
    return {'sum_mean': 2, 'sum': 1, 'mean_max': 2}[mode]


def mlp(in_dim: int, out_dim: int) -> torch.nn.Sequential:
    """2-layer MLP, as GIN's injective aggregation requires."""
    return torch.nn.Sequential(
        torch.nn.Linear(in_dim, out_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(out_dim, out_dim),
    )


def classifier_head(in_dim: int, dropout: float) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Dropout(dropout),
        torch.nn.Linear(in_dim, 1),
    )
