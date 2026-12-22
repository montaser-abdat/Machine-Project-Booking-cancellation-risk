"""Small helpers shared by the experiment scripts."""
import json

import joblib
import pandas as pd

from src import config
from src.data_cleaning import features_and_target
from src.preprocessing import fast_scorer   # noqa: F401  (re-exported for the experiments)
from src.select_model import CANDIDATES
from src.splitting import prospective_split


def load_xy():
    """Training rows and the primary (prospective) validation cohort. 2017 is never loaded here."""
    train, valid = prospective_split()
    return *features_and_target(train), *features_and_target(valid)


def selection() -> dict:
    return json.loads((config.RESULTS / "selection.json").read_text())


def best_params() -> dict:
    return json.loads((config.RESULTS / "best_params.json").read_text())


def load_candidate(name: str):
    return joblib.load(CANDIDATES / f"{name.split()[0].lower()}.joblib")


def chosen_threshold(name: str) -> float:
    table = pd.read_csv(config.RESULTS / "validation_comparison.csv")
    return float(table.query("model == @name and setting == 'tuned' and threshold_rule == 'cost-optimal'")["threshold"].iloc[0])


def save_table(rows, name: str) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS / f"{name}.csv", index=False)
    return table
