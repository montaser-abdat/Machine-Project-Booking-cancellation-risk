"""Regression tests for the problems found by the independent audit (docs/INDEPENDENT_ML_AUDIT.md)."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_loading import raw_csv_path
from src.model_specs import DT, KNN, LR, RF, SVM, make_model
from src.preprocessing import build_pipeline, fast_scorer, risk_scores
from src.select_model import choose_model
from src.splitting import development_split, prospective_split, time_folds

needs_data = pytest.mark.skipif(raw_csv_path(required=False) is None, reason="raw dataset not installed")


def created(df):
    return df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")


def test_customer_type_is_not_a_model_input():
    assert "customer_type" in config.EXCLUDED_COLUMNS and "customer_type" not in config.FEATURES


@needs_data
def test_primary_validation_has_no_booking_that_existed_before_the_model():
    _, valid = prospective_split()
    assert created(valid).min() > config.TRAIN_END
    # The original flaw: bookings already cancelled before the training period ended were counted as successes.
    status = pd.to_datetime(valid["reservation_status_date"])
    assert not ((valid[config.TARGET] == 1) & (status <= config.TRAIN_END)).any()


@needs_data
def test_every_cv_fold_scores_only_bookings_created_after_its_cutoff():
    train, _ = development_split()
    folds = time_folds(train)
    assert len(folds) == 3
    for past, future in folds:
        cutoff = train["arrival_date"].iloc[past].max()
        assert created(train.iloc[future]).min() > cutoff
        assert not set(past) & set(future)
        assert train["arrival_date"].iloc[future].max() <= config.TRAIN_END


def test_near_ties_are_broken_by_cross_validated_ranking():
    costs = {LR: 1000, DT: 1005, RF: 1004, KNN: 1008, SVM: 1200}
    assert choose_model(costs, {LR: .40, DT: .41, RF: .47, KNN: .43, SVM: .60}) == RF


def test_clear_cost_winner_ignores_the_tie_rule():
    assert choose_model({LR: 900, RF: 1000}, {LR: .1, RF: .9}) == LR


def test_fast_svm_scores_equal_sklearn():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({c: rng.integers(0, 5, 300).astype(float) for c in config.NUMERIC_FEATURES + config.BINARY_FEATURES}
                     | {c: rng.choice(["a", "b", "c"], 300) for c in config.CATEGORICAL_FEATURES})[config.FEATURES]
    y = (X["lead_time"] + rng.normal(size=300) > 2).astype(int)
    pipe = build_pipeline(make_model(SVM, C=1, gamma="scale")).fit(X, y)
    assert np.allclose(fast_scorer(pipe)(X), risk_scores(pipe, X), atol=1e-8)


@needs_data
def test_pipeline_learns_nothing_from_validation():
    """Fitting with and without validation rows present must give the same training-based statistics."""
    from src.data_cleaning import make_features
    train, valid = prospective_split()
    pipe = build_pipeline(make_model(LR)).fit(make_features(train), train[config.TARGET])
    prep = pipe.named_steps["preprocess"]
    scaler = prep.named_transformers_["numeric"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(train["lead_time"].mean())
    assert scaler.mean_[0] != pytest.approx(pd.concat([train, valid])["lead_time"].mean())
    assert list(make_features(valid).columns) == list(make_features(train).columns) == config.FEATURES
