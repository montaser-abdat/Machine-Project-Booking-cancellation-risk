"""Time-aware cross-validation and grid search inside the initial training period."""
import json
import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config
from src.data_cleaning import features_and_target
from src.metrics import best_threshold
from src.model_specs import GRIDS, KNN, NEEDS_SCALING, SVM, make_model
from src.preprocessing import build_pipeline, build_preprocessor, fast_scorer
from src.splitting import development_split, time_folds
from src.tracking import log_run

SVM_TUNING_ROWS = 10_000      # decision D6: kernel SVM is searched on a sample of each training fold
RANK_BY = "cv_ap_mean"        # decision D13: threshold-free ranking of the riskiest bookings


def grid(space: dict) -> list[dict]:
    return [dict(zip(space, values)) for values in product(*space.values())]


def fold_result(y_train, s_train, y_valid, s_valid) -> dict:
    return {"train_auc": roc_auc_score(y_train, s_train), "cv_auc": roc_auc_score(y_valid, s_valid),
            "train_ap": average_precision_score(y_train, s_train), "cv_ap": average_precision_score(y_valid, s_valid),
            "train_cost_per_1000": 1000 * best_threshold(y_train, s_train)["total_cost"] / len(y_train),
            "cv_cost_per_1000": 1000 * best_threshold(y_valid, s_valid)["total_cost"] / len(y_valid)}


def sample_rows(index: np.ndarray, size: int) -> np.ndarray:
    if len(index) <= size:
        return index
    return np.sort(np.random.default_rng(config.SEED).choice(index, size, replace=False))


def evaluate_config(name, params, X, y, folds, reducer=None, scale=None) -> list[dict]:
    """Fit on each past window, score the bookings created after it."""
    results = []
    for number, (past, future) in enumerate(folds, 1):
        past = sample_rows(past, SVM_TUNING_ROWS) if name == SVM else past
        start = time.perf_counter()
        pipe = build_pipeline(make_model(name, **params), NEEDS_SCALING[name] if scale is None else scale,
                              reducer() if reducer else None).fit(X.iloc[past], y[past])
        check = sample_rows(past, 5000)            # training-side score, on a sample for speed
        score = fast_scorer(pipe)
        row = fold_result(y[check], score(X.iloc[check]), y[future], score(X.iloc[future]))
        results.append({"fold": number, **row, "seconds": time.perf_counter() - start})
    return results


def evaluate_knn_grid(configs, X, y, folds) -> dict:
    """Same evaluation, but the neighbour search is done once per fold for the largest K."""
    largest = max(c["k"] for c in configs)
    results = {json.dumps(c): [] for c in configs}
    for number, (past, future) in enumerate(folds, 1):
        start = time.perf_counter()
        prep = build_preprocessor(scale=True).fit(X.iloc[past])
        search = make_model(KNN, k=largest).fit(prep.transform(X.iloc[past]), y[past])
        check = sample_rows(past, 5000)
        near_train = search.kneighbors(prep.transform(X.iloc[check]))
        near_future = search.kneighbors(prep.transform(X.iloc[future]))
        seconds = (time.perf_counter() - start) / len(configs)
        for c in configs:
            search.weights = c["weights"]
            s_train, s_valid = (search.scores_from_neighbors(d[:, :c["k"]], i[:, :c["k"]])
                                for d, i in (near_train, near_future))
            results[json.dumps(c)].append({"fold": number, **fold_result(y[check], s_train, y[future], s_valid),
                                           "seconds": seconds})
    return results


def run_search() -> pd.DataFrame:
    train, _ = development_split()                 # the validation period is not used in this file
    X, y = features_and_target(train)
    folds = time_folds(train)
    rows = []
    for name, space in GRIDS.items():
        configs = grid(space)
        shared = evaluate_knn_grid(configs, X, y, folds) if name == KNN else {}
        for params in configs:
            try:
                result = shared.get(json.dumps(params)) or evaluate_config(name, params, X, y, folds)
            except Exception as error:             # keep technical failures in the log, then continue
                log_run("EXP-3-search-v2", name, evaluated_on="cross-validation", hyperparameters=params,
                        status="failed", error=repr(error))
                continue
            table = pd.DataFrame(result)
            summary = {f"{c}_{stat}": getattr(table[c], stat)() for c in table.columns if c not in ("fold", "seconds")
                       for stat in ("mean", "std")}
            rows.append({"model": name, "params": json.dumps(params), **summary, "seconds": table["seconds"].sum()})
            log_run("EXP-3-search-v2", name, evaluated_on="cross-validation", hyperparameters=params, metrics=summary,
                    runtime=table["seconds"].sum(), cost_per_1000=summary["cv_cost_per_1000_mean"],
                    preprocessing="impute + one-hot" + (" + scale" if NEEDS_SCALING[name] else ""))
        print(name, "done:", len(configs), "configurations", flush=True)
    never_flag = [1000 * y[future].mean() for _, future in folds]      # reference: cost of doing nothing
    rows.append({"model": "Dummy: never flag", "params": "{}", "cv_auc_mean": .5, "cv_ap_mean": np.mean([y[future].mean() for _, future in folds]), "seconds": 0.0,
                 "cv_cost_per_1000_mean": np.mean(never_flag), "cv_cost_per_1000_std": np.std(never_flag, ddof=1)})
    out = pd.DataFrame(rows).sort_values(["model", RANK_BY], ascending=[True, False], kind="stable")
    out.to_csv(config.RESULTS / "tuning_cv.csv", index=False)
    best = {n: json.loads(g.iloc[0]["params"]) for n, g in out[out.model.isin(GRIDS)].groupby("model")}
    (config.RESULTS / "best_params.json").write_text(json.dumps(best, indent=2) + "\n")
    return out


if __name__ == "__main__":
    print(run_search().groupby("model").head(3).to_string())
