"""Preprocessing learns from training rows only and survives missing or unknown values."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import config
from src.preprocessing import build_pipeline, build_preprocessor, risk_scores
from src.splitting import time_folds


def booking_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    data = {c: rng.integers(0, 6, n).astype(float) for c in config.NUMERIC_FEATURES}
    data |= {c: rng.integers(0, 2, n).astype(float) for c in config.BINARY_FEATURES}
    data |= {c: rng.choice(["a", "b"], n) for c in config.CATEGORICAL_FEATURES}
    return pd.DataFrame(data)[config.FEATURES]


def test_scaler_uses_training_statistics_only():
    train, later = booking_frame(), booking_frame(seed=1) .assign(lead_time=1000.0)
    prep = build_preprocessor().fit(train)
    column = list(prep.get_feature_names_out()).index("lead_time")
    expected = (1000 - train["lead_time"].mean()) / train["lead_time"].std(ddof=0)
    assert prep.transform(later)[0, column] == pytest.approx(expected)


def test_missing_values_use_the_training_median():
    train = booking_frame().assign(lead_time=np.arange(200.0))
    prep = build_preprocessor(scale=False).fit(train)
    query = train.head(1).assign(lead_time=np.nan)
    assert prep.transform(query)[0, 0] == pytest.approx(99.5)


def test_unknown_category_does_not_crash():
    train = booking_frame()
    pipe = build_pipeline(LogisticRegression()).fit(train, np.arange(200) % 2)
    score = risk_scores(pipe, train.head(1).assign(market_segment="Brand new channel"))
    assert np.isfinite(score).all()


def test_folds_always_learn_from_the_past():
    arrival = pd.Series(pd.date_range("2015-07-01", "2016-06-30"))
    folds = time_folds(pd.DataFrame({"arrival_date": arrival, "lead_time": 0, "arrival_date_year": arrival.dt.year,
                                     "arrival_date_month": arrival.dt.month_name(), "arrival_date_day_of_month": arrival.dt.day}))
    assert len(folds) == 3
    for past, future in folds:
        assert arrival.iloc[past].max() < arrival.iloc[future].min()
