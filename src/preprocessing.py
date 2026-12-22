"""Preprocessing that is always fitted inside a scikit-learn Pipeline, on training rows only."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
