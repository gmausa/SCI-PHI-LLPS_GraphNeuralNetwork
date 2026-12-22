"""Explanation methods: TreeSHAP for the tree models, order-sensitivity for any model."""
from .order_sensitivity import (composition_dependence, composition_pairs,
                                occlusion_profile, pair_divergence,
                                residue_type_profile)
from .shap_explainer import treeshap_importance

__all__ = ['treeshap_importance', 'composition_pairs', 'pair_divergence',
           'occlusion_profile', 'residue_type_profile',
           'composition_dependence']
