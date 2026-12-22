"""The selection rule must follow the written decision D7."""
import numpy as np
import pandas as pd

from src import config
from src.model_specs import DT, KNN, LR, RF, SVM
from src.select_model import choose_model, day_bootstrap


def test_lowest_cost_wins_when_clearly_better():
    assert choose_model({LR: 1000, DT: 990, RF: 900, KNN: 950, SVM: 940}) == RF


def test_simplest_model_wins_a_near_tie():
    assert choose_model({LR: 1005, DT: 1200, RF: 1000, KNN: 1100, SVM: 998}) == LR


def test_bootstrap_difference_is_zero_against_itself():
    days = pd.to_datetime(["2016-07-01"] * 3 + ["2016-07-02"] * 3)
    valid = pd.DataFrame({"arrival_date": days, config.TARGET: [1, 0, 1, 0, 0, 1]})
    decisions = {"never": np.zeros(6, int), "always": np.ones(6, int)}
    table = day_bootstrap(valid, decisions, "never", repeats=50).set_index("policy")
    assert table.loc["never", ["cost_difference_per_1000", "ci_low", "ci_high"]].eq(0).all()
    assert table.loc["always", "cost_difference_per_1000"] == 1000 * (3 * 2 - 3) / 6
