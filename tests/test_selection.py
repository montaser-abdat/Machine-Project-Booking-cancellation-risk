"""Uncertainty of cost differences. The selection rule itself is tested in test_audit_regressions.py."""
import numpy as np
import pandas as pd

from src import config
from src.select_model import day_bootstrap


def test_bootstrap_difference_is_zero_against_itself():
    days = pd.to_datetime(["2016-07-01"] * 3 + ["2016-07-02"] * 3)
    valid = pd.DataFrame({"arrival_date": days, config.TARGET: [1, 0, 1, 0, 0, 1]})
    decisions = {"never": np.zeros(6, int), "always": np.ones(6, int)}
    table = day_bootstrap(valid, decisions, "never", repeats=50).set_index("policy")
    assert table.loc["never", ["cost_difference_per_1000", "ci_low", "ci_high"]].eq(0).all()
    assert table.loc["always", "cost_difference_per_1000"] == 1000 * (3 * 2 - 3) / 6
