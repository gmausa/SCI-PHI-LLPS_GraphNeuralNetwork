"""
TreeSHAP for the tree models. Descriptive only: the model is fit on all the
data given, and correlated features (dipeptides determine composition) share
attribution in ways that are not causal.
"""
from __future__ import annotations

import numpy as np


def treeshap_importance(data, model_name: str = 'rf', features: str = 'all',
                        seed: int = 0,
                        top_k: int | None = 20) -> list[tuple[str, float]]:
    """
    Global mean |SHAP| per feature, descending.

    Returns (feature_name, importance) pairs, the first ``top_k`` of them, or
    every feature when ``top_k`` is None.
    """
    import shap

    from ..data.features import get_extractor
    from ..models.base import get_model

    extractor = get_extractor(features)
    X = extractor.fit_transform(data.sequences)
    names = extractor.feature_names

    model = get_model(model_name, seed=seed, feature_names=names)
    model.fit(X, data.y)

    pipeline = model.pipeline_
    estimator = pipeline.named_steps['clf']
    X_transformed = X
    for step_name, step in pipeline.steps[:-1]:
        X_transformed = step.transform(X_transformed)

    values = shap.TreeExplainer(estimator).shap_values(X_transformed)
    if isinstance(values, list):                 # older API: one array per class
        values = values[1]
    elif getattr(values, 'ndim', 2) == 3:        # newer API: (n, d, n_classes)
        values = values[:, :, 1]

    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[::-1][:top_k]
    return [(names[i], float(importance[i])) for i in order]
