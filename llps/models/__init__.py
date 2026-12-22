"""Model registry. Importing this package registers every built-in model."""
from .base import BaseModel, get_model, register, available_models, REGISTRY
from . import classical  # noqa: F401

try:                     # graph models need torch + torch_geometric
    from . import gnn    # noqa: F401
except ImportError:      # pragma: no cover
    pass

__all__ = ['BaseModel', 'get_model', 'register', 'available_models', 'REGISTRY']
