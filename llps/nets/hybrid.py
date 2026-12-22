"""
Hybrid readout: graph embedding concatenated with a classical feature vector.

Dense features are standardised with fixed statistics from the training fold,
held as buffers. ``BatchNorm1d`` is not used: it fails on a batch of one, and
its statistics would not be fold-fitted.
"""
from __future__ import annotations

import torch

from .blocks import classifier_head


class HybridReadout(torch.nn.Module):
    """Wraps a graph backbone and fuses its embedding with dense features."""

    def __init__(self, backbone: torch.nn.Module, feature_dim: int,
                 hidden_dim: int = 32, dropout: float = 0.4,
                 feature_mean: torch.Tensor | None = None,
                 feature_std: torch.Tensor | None = None):
        super().__init__()
        self.backbone = backbone
        # feature mean and sd from the training fold, stored as buffers
        self.register_buffer(
            'feature_mean',
            torch.zeros(feature_dim) if feature_mean is None
            else feature_mean.reshape(-1).float())
        self.register_buffer(
            'feature_std',
            torch.ones(feature_dim) if feature_std is None
            else feature_std.reshape(-1).float())
        self.feature_encoder = torch.nn.Sequential(
            torch.nn.Linear(feature_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
        )
        self.classifier = classifier_head(
            backbone.embedding_dim + hidden_dim, dropout)

    def normalise(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.feature_mean) / self.feature_std

    def forward(self, x, edge_index, batch, features, edge_attr=None,
                pos_enc=None):
        graph_embedding = self.backbone.embed(x, edge_index, batch, edge_attr,
                                              pos_enc)
        dense = self.feature_encoder(self.normalise(features))
        return self.classifier(
            torch.cat([graph_embedding, dense], dim=1)).squeeze(-1)


class DenseOnly(torch.nn.Module):
    """:class:`HybridReadout` without the graph branch."""

    def __init__(self, feature_dim: int, hidden_dim: int = 8,
                 dropout: float = 0.4,
                 feature_mean: torch.Tensor | None = None,
                 feature_std: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer(
            'feature_mean',
            torch.zeros(feature_dim) if feature_mean is None
            else feature_mean.reshape(-1).float())
        self.register_buffer(
            'feature_std',
            torch.ones(feature_dim) if feature_std is None
            else feature_std.reshape(-1).float())
        self.feature_encoder = torch.nn.Sequential(
            torch.nn.Linear(feature_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
        )
        self.classifier = classifier_head(hidden_dim, dropout)

    def forward(self, features):
        dense = (features - self.feature_mean) / self.feature_std
        return self.classifier(self.feature_encoder(dense)).squeeze(-1)
