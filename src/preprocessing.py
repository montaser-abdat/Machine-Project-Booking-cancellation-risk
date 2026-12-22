"""Preprocessing that is always fitted inside a scikit-learn Pipeline, on training rows only."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from src.config import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Median imputation (+ scaling) for numbers, one-hot encoding for categories.

    Categories seen fewer than 30 times in training share one 'infrequent' column. An unknown
    category at prediction time goes to that column too, so the app cannot crash on it.
    """
    numeric = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", Pipeline(numeric), NUMERIC_FEATURES),
        ("binary", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)


def build_pipeline(model, scale: bool = True, reducer=None) -> Pipeline:
    """preprocess -> optional feature selection / PCA -> model."""
    steps = [("preprocess", build_preprocessor(scale))]
    if reducer is not None:
        steps.append(("reduce", reducer))
    return Pipeline(steps + [("model", model)])


def risk_scores(pipeline, X):
    """Continuous score for class 1: vote/leaf share where available, otherwise the SVM margin."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def fast_scorer(pipe):
    """Same scores as risk_scores(pipe, X), but quick enough for hundreds of repeated evaluations.

    scikit-learn evaluates an RBF SVM one row at a time. The margin is a sum of
    coefficient x exp(-gamma x squared distance) over support vectors, so identical support vectors
    can be merged and the whole sum written as one matrix product. tests/test_audit_regressions.py checks
    that both give the same scores."""
    model = pipe.named_steps["model"]
    if not isinstance(model, SVC):
        return lambda X: risk_scores(pipe, X)
    vectors, position = np.unique(model.support_vectors_, axis=0, return_inverse=True)
    weights = np.bincount(position.ravel(), weights=model.dual_coef_.ravel())
    norms, gamma = (vectors ** 2).sum(axis=1), model._gamma

    def score(X):
        A, out = pipe[:-1].transform(X), []
        for part in np.array_split(A, max(1, len(A) // 1000)):
            squared = (part ** 2).sum(axis=1)[:, None] - 2 * part @ vectors.T + norms
            out.append(np.exp(-gamma * squared) @ weights)
        return np.concatenate(out) + model.intercept_[0]
    return score
