"""Published tables must equal what the saved predictions say. Nothing is refitted or re-evaluated."""
import json

import pandas as pd
import pytest

from src import config
from src.metrics import all_metrics

FINAL = config.FINAL_TEST_DIR / "results.csv"


@pytest.mark.skipif(not (config.RESULTS / "validation_predictions.csv.gz").exists(), reason="experiments not run yet")
def test_validation_table_matches_saved_scores():
    scores = pd.read_csv(config.RESULTS / "validation_predictions.csv.gz")
    table = pd.read_csv(config.RESULTS / "validation_comparison.csv").query("setting == 'tuned'")
    scores = scores[scores["primary"]]          # the table describes the prospective cohort
    assert len(table) == 10
    for row in table.itertuples():
        again = all_metrics(scores["actual"], scores[row.model] >= row.threshold, scores[row.model])
        assert (again["tp"], again["fp"], again["fn"], again["tn"], again["total_cost"]) == (row.tp, row.fp, row.fn, row.tn, row.total_cost)
        assert again["roc_auc"] == pytest.approx(row.roc_auc, abs=1e-6)


@pytest.mark.skipif(not (config.RESULTS / "validation_comparison.csv").exists(), reason="experiments not run yet")
def test_every_cost_equals_fn_plus_two_fp():
    for path in [config.RESULTS / "validation_comparison.csv", config.RESULTS / "exp2_features.csv", *([FINAL] if FINAL.exists() else [])]:
        table = pd.read_csv(path)
        assert (table["total_cost"] == table["fn"] + 2 * table["fp"]).all()


@pytest.mark.skipif(not FINAL.exists(), reason="final evaluation not run yet")
def test_final_table_matches_saved_predictions_and_frozen_threshold():
    frozen = json.loads((config.ARTIFACTS / "frozen_config.json").read_text())
    saved = pd.read_csv(config.FINAL_TEST_DIR / "predictions.csv.gz")
    row = pd.read_csv(FINAL).iloc[0]
    assert ((saved["score"] >= frozen["threshold"]).astype(int) == saved["flagged"]).all()
    saved = saved[saved["primary"]]
    again = all_metrics(saved["actual"], saved["flagged"], saved["score"])
    assert (again["tp"], again["fp"], again["fn"], again["tn"]) == (row.tp, row.fp, row.fn, row.tn)
    lock = json.loads((config.FINAL_TEST_DIR / "EVALUATION_LOCK.json").read_text())
    assert lock["model_sha256"] == frozen["model_sha256"] and lock["status"] == "completed"
