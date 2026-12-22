"""The saved model must give the app the same answers it gave during validation."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config, prediction
from src.data_loading import raw_csv_path

pytestmark = pytest.mark.skipif(not (config.ARTIFACTS / "frozen_config.json").exists(), reason="model not frozen yet")


@pytest.fixture(scope="module")
def bundle():
    return prediction.load_bundle()


def test_defaults_are_a_valid_booking(bundle):
    assert prediction.validate_booking(bundle.config["defaults"], bundle.config) == []


@pytest.mark.parametrize("change, message", [
    ({"adults": 0, "children": 0, "babies": 0}, "guest"), ({"lead_time": -1}, "Lead time"),
    ({"stays_in_week_nights": 0, "stays_in_weekend_nights": 0}, "night"), ({"lead_time": "soon"}, "number"),
    ({"adults": 2.5}, "whole number")])
def test_invalid_bookings_are_explained(bundle, change, message):
    errors = prediction.validate_booking(bundle.config["defaults"] | change, bundle.config)
    assert any(message in e for e in errors)


def test_assessment_is_consistent_with_the_threshold(bundle):
    result = prediction.assess(bundle, bundle.config["defaults"])
    assert result["flagged"] == (result["score"] >= bundle.config["threshold"])
    assert len(result["similar"]) == 5
    assert result["similar"]["distance"].is_monotonic_increasing


def test_missing_optional_and_unknown_values_do_not_crash(bundle):
    booking = bundle.config["defaults"] | {"children": None, "meal": None, "market_segment": "Hologram"}
    result = prediction.assess(bundle, booking)
    assert 0 <= result["score"] <= 1 or bundle.config["model"] == "SVM (RBF)"
    assert any("Hologram" in w for w in result["warnings"])


def test_lead_time_beyond_the_validated_range_gets_a_warning(bundle):
    result = prediction.assess(bundle, bundle.config["defaults"] | {"lead_time": 340, "market_segment": "Groups"})
    assert any("less certain" in w for w in result["warnings"])


def test_extreme_values_get_a_warning(bundle):
    result = prediction.assess(bundle, bundle.config["defaults"] | {"lead_time": 5000})
    assert any("outside" in w for w in result["warnings"])


@pytest.mark.skipif(raw_csv_path(required=False) is None, reason="raw dataset not installed")
def test_saved_model_reproduces_saved_validation_predictions(bundle):
    from src.data_cleaning import features_and_target
    from src.preprocessing import risk_scores
    from src.splitting import prospective_split
    X, y = features_and_target(prospective_split()[1])
    saved = pd.read_csv(config.RESULTS / "validation_predictions.csv.gz").query("primary")
    scores = risk_scores(bundle.model, X)
    assert np.allclose(scores, saved[bundle.config["model"]], atol=1e-7)
    cost = json.loads((config.RESULTS / "selection.json").read_text())["validation_cost"][bundle.config["model"]]
    flagged = scores >= bundle.config["threshold"]
    assert 2 * int(flagged[y == 0].sum()) + int((~flagged[y == 1]).sum()) == cost
