"""
Classical (feature-based) models.

Hyperparameters are fixed library defaults, so no nested CV is needed. Imputation and scaling sit inside each pipeline, so they are fit on
training folds only.
"""
from __future__ import annotations

import numpy as np

from .base import BaseModel, register


class _SklearnPipelineModel(BaseModel):
    """Shared plumbing for scikit-learn pipelines."""
    representation = 'features'

    def _build(self):
        raise NotImplementedError

    def fit(self, X_train, y_train):
        self.pipeline_ = self._build()
        self.pipeline_.fit(X_train, y_train)
        return self

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X)[:, 1]


@register('rf')
class RandomForest(_SklearnPipelineModel):
    """Random Forest, class-weight balanced for the ~1:3.4 imbalance."""

    def _build(self):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('clf', RandomForestClassifier(
                n_estimators=self.params.get('n_estimators', 500),
                min_samples_leaf=self.params.get('min_samples_leaf', 2),
                class_weight='balanced', random_state=self.seed, n_jobs=-1)),
        ])


@register('svm')
class SupportVectorMachine(_SklearnPipelineModel):
    """RBF-kernel SVM. Scaling is essential and lives in the pipeline."""

    def _build(self):
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        return Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
            ('clf', SVC(C=self.params.get('C', 1.0), gamma='scale',
                        probability=True, class_weight='balanced',
                        random_state=self.seed)),
        ])


@register('logreg')
class LogisticRegressionModel(_SklearnPipelineModel):
    """L2 logistic regression -- a linear reference point."""

    def _build(self):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        return Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
            ('clf', LogisticRegression(
                C=self.params.get('C', 1.0), max_iter=5000,
                class_weight='balanced', random_state=self.seed)),
        ])


@register('gbm')
class GradientBoosting(_SklearnPipelineModel):
    """Histogram gradient boosting. Handles NaN natively; no imputation needed."""

    def _build(self):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ('clf', HistGradientBoostingClassifier(
                max_iter=self.params.get('max_iter', 300),
                learning_rate=self.params.get('learning_rate', 0.05),
                class_weight='balanced', random_state=self.seed)),
        ])


@register('linsvm')
class LinearSVM(_SklearnPipelineModel):
    """Linear-kernel SVM: the RBF model without the non-linear boundary."""

    def _build(self):
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        return Pipeline([
            ('scale', StandardScaler()),
            ('clf', SVC(C=self.params.get('C', 1.0), kernel='linear',
                        class_weight='balanced', probability=True,
                        random_state=self.seed)),
        ])


@register('extratrees')
class ExtraTrees(_SklearnPipelineModel):
    """Extremely randomised trees: random split thresholds, lower variance than ``rf``."""

    def _build(self):
        from sklearn.ensemble import ExtraTreesClassifier
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ('clf', ExtraTreesClassifier(
                n_estimators=self.params.get('n_estimators', 300),
                max_depth=self.params.get('max_depth', None),
                min_samples_leaf=self.params.get('min_samples_leaf', 2),
                class_weight='balanced_subsample',
                random_state=self.seed, n_jobs=-1)),
        ])


@register('knn')
class KNearestNeighbours(_SklearnPipelineModel):
    """k-NN: do peptides close in feature space share a label?"""

    def _build(self):
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        return Pipeline([
            ('scale', StandardScaler()),
            ('clf', KNeighborsClassifier(
                n_neighbors=self.params.get('n_neighbors', 5),
                weights=self.params.get('weights', 'distance'))),
        ])


@register('gnb')
class GaussianNaiveBayes(_SklearnPipelineModel):
    """Gaussian naive Bayes: every feature independent given the label."""

    def _build(self):
        from sklearn.naive_bayes import GaussianNB
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        return Pipeline([
            ('scale', StandardScaler()),
            ('clf', GaussianNB()),
        ])


@register('prior')
class PriorBaseline(BaseModel):
    """Predicts the training-set positive rate for everything (AUROC 0.5 per fold)."""
    representation = 'features'

    def fit(self, X_train, y_train):
        self.rate_ = float(np.mean(y_train))
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.rate_)


@register('grk')
class GRKFractionRule(BaseModel):
    """
    Untrained rule: score = fraction of residues that are G, R or K. Needs a
    feature set with residue frequencies.
    """
    representation = 'features'
    compatible_features = ('aac', 'all')

    def __init__(self, seed: int = 0, **kwargs):
        super().__init__(seed=seed, **kwargs)
        self.columns_ = None

    def fit(self, X_train, y_train):
        names = self.params.get('feature_names')
        if names is None:
            raise ValueError("model 'grk' needs feature_names; use --features aac")
        self.columns_ = [i for i, n in enumerate(names)
                         if n in ('aac_G', 'aac_R', 'aac_K')]
        if len(self.columns_) != 3:
            raise ValueError("model 'grk' requires the 'aac' feature set "
                             "(needs aac_G, aac_R, aac_K)")
        return self

    def predict_proba(self, X):
        return X[:, self.columns_].sum(axis=1)
