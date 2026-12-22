"""Small helpers shared by the experiment scripts."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC

from src import config
from src.data_cleaning import features_and_target
from src.preprocessing import risk_scores
from src.select_model import CANDIDATES
from src.splitting import development_split


def load_xy():
    """Training and validation features and labels. 2017 is never loaded here."""
    train, valid = development_split()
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


def fast_scorer(pipe):
    """Same scores as risk_scores(pipe, X), but quick enough for hundreds of repeated evaluations.

    scikit-learn evaluates an RBF SVM one row at a time. The margin is a sum of
    coefficient x exp(-gamma x squared distance) over support vectors, so identical support vectors
    can be merged and the whole sum written as one matrix product. main() below checks the equality."""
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


if __name__ == "__main__":
    import time
    X_valid = load_xy()[2].head(4000)
    pipeline = load_candidate(selection()["selected_model"])
    start = time.perf_counter(); slow = risk_scores(pipeline, X_valid); middle = time.perf_counter()
    quick = fast_scorer(pipeline)(X_valid)
    print(f"largest difference {np.abs(slow - quick).max():.2e}, {middle - start:.1f} s vs {time.perf_counter() - middle:.1f} s")
