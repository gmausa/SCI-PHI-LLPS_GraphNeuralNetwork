"""
Common model interface, so the protocol scores every model by the same code.

To add a model, subclass :class:`BaseModel`, set ``representation``
(``'features'``, ``'graphs'`` or ``'hybrid'``), implement ``fit`` and
``predict_proba``, and decorate it with ``@register('name')``. ``fit`` sees
training data only: anything learned from data is learned there.
``predict_proba`` returns P(positive) per row, in input order.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np

REGISTRY: dict[str, Callable[..., 'BaseModel']] = {}


def register(name: str):
    """Register a model class under ``name``."""
    def decorator(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return decorator


def get_model(name: str, **kwargs) -> 'BaseModel':
    if name not in REGISTRY:
        raise ValueError(f'unknown model {name!r}; available: {sorted(REGISTRY)}')
    return REGISTRY[name](**kwargs)


def available_models() -> list[str]:
    return sorted(REGISTRY)


class BaseModel(ABC):
    """Base class for every model in the comparison."""

    #: Registry key, set by @register.
    name: str = 'unnamed'
    #: What this model consumes: 'features' (ndarray) or 'graphs' (list[Data]).
    representation: str = 'features'
    #: True would require nested CV. No current model tunes.
    tunes_hyperparameters: bool = False
    #: Feature sets this model can consume; None means any.
    compatible_features: tuple[str, ...] | None = None
    #: False when the model has no embedding layer for ``node_features='learned'``.
    supports_learned_embeddings: bool = True
    #: False for a model that borrows the graph training loop but never reads
    #: the graph (``mlp``); its runs then record no graph options.
    uses_graph_inputs: bool = True

    @classmethod
    def accepts_features(cls, features: str | None) -> bool:
        if cls.compatible_features is None or features is None:
            return True
        return features in cls.compatible_features

    @classmethod
    def accepts_node_features(cls, node_features: str | None) -> bool:
        """Whether this model can consume the named residue representation."""
        if node_features is None:
            return True
        from ..data.node_features import get_node_featurizer
        if get_node_featurizer(node_features).is_index:
            return cls.supports_learned_embeddings
        return True

    def __init__(self, seed: int = 0, **kwargs: Any):
        self.seed = seed
        self.params = kwargs

    @abstractmethod
    def fit(self, X_train, y_train: np.ndarray) -> 'BaseModel':
        """Fit on training data only."""

    @abstractmethod
    def predict_proba(self, X) -> np.ndarray:
        """Return P(positive) per row, aligned to input order."""

    def describe(self) -> dict:
        """Configuration recorded in the results manifest."""
        return {'model': self.name, 'representation': self.representation,
                'seed': self.seed, 'params': dict(self.params),
                'tunes_hyperparameters': self.tunes_hyperparameters}
