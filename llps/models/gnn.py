"""
Graph neural network models, sharing one training loop: class-weighted
``BCEWithLogitsLoss``, and early stopping on validation AUPRC over a grouped
split carved from the training fold.

Default widths are budgeted against the 46 development positives, at roughly
20-65 parameters per positive, so architectures are compared at similar
capacity. ``hidden_dim``, ``heads`` and ``fusion_dim`` remain overridable.
Two layers, since the graphs are small.
"""
from __future__ import annotations

import numpy as np

from ..progress import advance, task
from .base import BaseModel, register


class _GraphModel(BaseModel):
    """Shared training loop for graph models."""
    representation = 'graphs'

    def _build_network(self, in_dim: int, is_index: bool):
        raise NotImplementedError

    def _forward(self, net, batch):
        return net(batch.x, batch.edge_index, batch.batch,
                   edge_attr=getattr(batch, 'edge_attr', None),
                   pos_enc=getattr(batch, 'pos_enc', None))

    def _pos_dim(self) -> int:
        """Width of the positional encoding, or 0 when it is switched off."""
        from ..data.graphs import POSITIONAL_DIM
        return POSITIONAL_DIM if self.params.get('positional', False) else 0

    def fit(self, X_train, y_train, val_data=None, val_mask=None):
        """
        Train, keeping the epoch with the best validation AUPRC (1-based in
        ``best_epoch_``, None if none was scored). ``val_mask`` restricts the
        rows that score is computed on.
        """
        import torch
        import torch.nn.functional as F
        from torch_geometric.loader import DataLoader

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        epochs = self.params.get('epochs', 200)
        batch_size = self.params.get('batch_size', 32)
        patience = self.params.get('patience', 30)

        sample = X_train[0]
        is_index = sample.x.dtype in (torch.long, torch.int64)
        in_dim = int(sample.x.shape[1])
        self.net_ = self._build_network(in_dim, is_index)

        opt = torch.optim.Adam(self.net_.parameters(),
                               lr=self.params.get('lr', 1e-3),
                               weight_decay=self.params.get('weight_decay', 5e-4))

        n_pos = max(int(np.sum(y_train)), 1)
        pos_weight = torch.tensor([(len(y_train) - n_pos) / n_pos],
                                  dtype=torch.float)

        loader = DataLoader(X_train, batch_size=batch_size, shuffle=True)
        best_state, best_score, since_improve = None, -np.inf, 0
        self.best_epoch_, self.epochs_run_ = None, 0

        with task('epochs', total=epochs, transient=True) as progress:
            for epoch in range(epochs):
                self.net_.train()
                for batch in loader:
                    opt.zero_grad()
                    logit = self._forward(self.net_, batch)
                    F.binary_cross_entropy_with_logits(
                        logit, batch.y, pos_weight=pos_weight).backward()
                    opt.step()
                self.epochs_run_ = epoch + 1

                if not val_data or len(val_data[0]) == 0:
                    advance(progress)
                    continue
                from sklearn.metrics import average_precision_score
                val_graphs, val_y = val_data
                keep = (np.ones(len(val_y), bool) if val_mask is None
                        else np.asarray(val_mask, bool))
                val_y = np.asarray(val_y)[keep]
                if len(set(val_y)) < 2:
                    advance(progress)
                    continue
                score = average_precision_score(
                    val_y, self._infer(val_graphs)[keep])
                if score > best_score:
                    best_score, since_improve = score, 0
                    self.best_epoch_ = epoch + 1
                    best_state = {k: v.detach().clone()
                                  for k, v in self.net_.state_dict().items()}
                else:
                    since_improve += 1
                advance(progress,
                        suffix=f'best {best_score:.3f} patience {since_improve}/{patience}')
                if since_improve >= patience:
                    break                     # early stop

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def _infer(self, graphs) -> np.ndarray:
        import torch
        from torch_geometric.loader import DataLoader
        self.net_.eval()
        out = []
        with torch.no_grad():
            for batch in DataLoader(graphs, batch_size=256, shuffle=False):
                out.append(torch.sigmoid(self._forward(self.net_, batch)).cpu().numpy())
        return np.concatenate(out)

    def predict_proba(self, X):
        return self._infer(X)

    def learned_residue_table(self):
        """The fitted 20 x d embedding table when ``node_features='learned'``."""
        encoder = getattr(self.net_, 'encoder', None)
        return encoder.learned_table() if encoder is not None else None


@register('gatv2')
class GATv2Model(_GraphModel):
    """2-layer GATv2 (Brody et al., ICLR 2022), edge-aware via ``edge_dim``."""

    def _build_network(self, in_dim, is_index):
        from ..data.graphs import EDGE_DIM
        from ..nets.gatv2 import PeptideGATv2
        return PeptideGATv2(in_dim=in_dim,
                            hidden_dim=self.params.get('hidden_dim', 12),
                            heads=self.params.get('heads', 2),
                            dropout=self.params.get('dropout', 0.4),
                            edge_dim=EDGE_DIM, is_index=is_index,
                            pooling=self.params.get('pooling', 'sum_mean'),
                            pos_dim=self._pos_dim())


@register('gine')
class GINEModel(_GraphModel):
    """2-layer GINE: sum aggregation can count local patterns, as dipeptide counts do."""

    def _build_network(self, in_dim, is_index):
        from ..data.graphs import EDGE_DIM
        from ..nets.gine import PeptideGINE
        return PeptideGINE(in_dim=in_dim,
                           hidden_dim=self.params.get('hidden_dim', 16),
                           dropout=self.params.get('dropout', 0.4),
                           edge_dim=EDGE_DIM, is_index=is_index,
                           pooling=self.params.get('pooling', 'sum_mean'),
                           pos_dim=self._pos_dim())


@register('rgcn')
class RGCNModel(_GraphModel):
    """2-layer relational GCN: one weight matrix (basis-decomposed) per edge relation."""

    def _build_network(self, in_dim, is_index):
        from ..data.graphs import EDGE_DIM
        from ..nets.rgcn import PeptideRGCN
        return PeptideRGCN(in_dim=in_dim,
                           hidden_dim=self.params.get('hidden_dim', 16),
                           dropout=self.params.get('dropout', 0.4),
                           edge_dim=EDGE_DIM, is_index=is_index,
                           pooling=self.params.get('pooling', 'sum_mean'),
                           pos_dim=self._pos_dim(),
                           num_bases=self.params.get('num_bases', 2))


@register('cnn')
class SequenceCNN(_GraphModel):
    """
    1-D CNN over the chain. Reads the same ``Data`` objects as the graph models
    and ignores ``edge_index``, so only the architecture differs.
    """

    def _build_network(self, in_dim, is_index):
        from ..nets.cnn import PeptideCNN
        return PeptideCNN(in_dim=in_dim,
                          hidden_dim=self.params.get('hidden_dim', 16),
                          dropout=self.params.get('dropout', 0.4),
                          kernel_sizes=tuple(
                              self.params.get('kernel_sizes', (2, 3))),
                          is_index=is_index, pos_dim=self._pos_dim())


@register('gat')
class GATModel(_GraphModel):
    """
    Original 2-layer GAT, kept for comparison: static attention, no
    ``edge_attr``, mean+max pooling, no embedding layer for ``learned``.
    """
    supports_learned_embeddings = False

    def _forward(self, net, batch):
        return net(batch.x, batch.edge_index, batch.batch)   # no edges, no pos

    def _build_network(self, in_dim, is_index):
        if is_index:
            raise ValueError("legacy 'gat' does not support node_features="
                             "'learned'; use gatv2 or gine")
        from ..nets.gat import PeptideGAT
        return PeptideGAT(in_dim=in_dim,
                          hidden_dim=self.params.get('hidden_dim', 12),
                          heads=self.params.get('heads', 2),
                          dropout=self.params.get('dropout', 0.4))


@register('hybrid')
class HybridModel(_GraphModel):
    """
    Graph backbone fused with a classical feature vector before the classifier.
    The protocol builds graphs and fits a feature extractor on the training fold.
    """
    representation = 'hybrid'

    def _build_network(self, in_dim, is_index):
        from ..data.graphs import EDGE_DIM
        from ..nets.gine import PeptideGINE
        from ..nets.gatv2 import PeptideGATv2
        from ..nets.hybrid import HybridReadout

        backbone_name = self.params.get('backbone', 'gine')
        common = dict(in_dim=in_dim, hidden_dim=self.params.get('hidden_dim', 16),
                      dropout=self.params.get('dropout', 0.4), edge_dim=EDGE_DIM,
                      is_index=is_index,
                      pooling=self.params.get('pooling', 'sum_mean'),
                      pos_dim=self._pos_dim())
        if backbone_name == 'gatv2':
            backbone = PeptideGATv2(heads=self.params.get('heads', 2), **common)
        elif backbone_name == 'gine':
            backbone = PeptideGINE(**common)
        else:
            raise ValueError(f'unknown hybrid backbone {backbone_name!r}; '
                             "expected 'gine' or 'gatv2'")
        return HybridReadout(backbone, feature_dim=self._feature_dim,
                             hidden_dim=self.params.get('fusion_dim', 8),
                             dropout=self.params.get('dropout', 0.4),
                             feature_mean=self._feature_mean,
                             feature_std=self._feature_std)

    def _forward(self, net, batch):
        return net(batch.x, batch.edge_index, batch.batch,
                   features=batch.dense_features,
                   edge_attr=getattr(batch, 'edge_attr', None),
                   pos_enc=getattr(batch, 'pos_enc', None))

    def fit(self, X_train, y_train, val_data=None, val_mask=None):
        """Standardise ``dense_features`` with statistics of ``X_train`` only, then train."""
        import torch

        self._feature_dim = int(X_train[0].dense_features.shape[-1])
        stacked = torch.cat([g.dense_features.reshape(1, -1) for g in X_train])
        self._feature_mean = stacked.mean(dim=0)
        std = stacked.std(dim=0)
        std[std < 1e-8] = 1.0              # constant columns must not divide by ~0
        self._feature_std = std
        return super().fit(X_train, y_train, val_data=val_data,
                           val_mask=val_mask)


@register('hybrid-small')
class HybridSmallModel(HybridModel):
    """The hybrid with a 4-unit fusion layer, inside the other neural models' parameter range."""

    def _build_network(self, in_dim, is_index):
        self.params.setdefault('fusion_dim', 4)
        return super()._build_network(in_dim, is_index)


@register('mlp')
class MLPModel(HybridModel):
    """
    The hybrid's dense branch alone: a small network on the feature vector. A
    ``hybrid`` only to share the training loop and early stopping; it never
    reads the graph.
    """
    uses_graph_inputs = False

    def _build_network(self, in_dim, is_index):
        from ..nets.hybrid import DenseOnly
        return DenseOnly(feature_dim=self._feature_dim,
                         hidden_dim=self.params.get('hidden_dim', 8),
                         dropout=self.params.get('dropout', 0.4),
                         feature_mean=self._feature_mean,
                         feature_std=self._feature_std)

    def _forward(self, net, batch):
        return net(batch.dense_features)
