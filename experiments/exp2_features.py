"""Experiment 2: all features vs a selected subset vs PCA, plus a leakage demonstration."""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import OneHotEncoder

from experiments.common import best_params, load_xy, save_table, selection
from src import config
from src.metrics import all_metrics, best_threshold
from src.model_specs import KNN, LR, NEEDS_SCALING, make_model
from src.plotting import INK, KEPT, save
from src.preprocessing import build_pipeline, fast_scorer
from src.splitting import prospective_split, time_folds
from src.tracking import log_run
from src.tuning import evaluate_config

SUBSETS = [10, 20, 30]
VARIANCES = [.80, .90, .95]
REDUCERS = ([("All features", None)]
            + [(f"Best {k} columns", lambda k=k: SelectKBest(f_classif, k=k)) for k in SUBSETS]
            + [(f"PCA {v:.0%} variance", lambda v=v: PCA(n_components=v, svd_solver="full")) for v in VARIANCES])


def compare_reducers(X, y, Xv, yv, folds):
    rows, chosen = [], {}
    for name in (LR, KNN):
        params = best_params()[name]
        for label, reducer in REDUCERS:
            cv = evaluate_config(name, params, X, y, folds, reducer=reducer)
            pipe = build_pipeline(make_model(name, **params), NEEDS_SCALING[name], reducer() if reducer else None).fit(X, y)
            scores = fast_scorer(pipe)(Xv)
            best = best_threshold(yv, scores)
            metrics = all_metrics(yv, scores >= best["threshold"], scores)
            fitted = pipe.named_steps.get("reduce")
            columns = pipe[:-1].transform(X.head(1)).shape[1]
            if isinstance(fitted, SelectKBest):
                names = pipe.named_steps["preprocess"].get_feature_names_out()
                chosen[label] = names[np.argsort(-fitted.scores_)[:fitted.k]].tolist()
            rows.append({"model": name, "features": label, "columns_used": columns,
                         "cv_cost_per_1000": np.mean([r["cv_cost_per_1000"] for r in cv]),
                         "cv_auc": np.mean([r["cv_auc"] for r in cv]),
                         "cv_average_precision": np.mean([r["cv_ap"] for r in cv]), **metrics})
            log_run("EXP-2-features", name, evaluated_on="validation", hyperparameters=params, features=label,
                    metrics=metrics, cost_per_1000=metrics["cost_per_1000"])
            print(name, label, columns, round(rows[-1]["cv_cost_per_1000"], 1), round(metrics["roc_auc"], 4), metrics["total_cost"], flush=True)
    (config.RESULTS / "exp2_selected_columns.json").write_text(json.dumps(chosen, indent=2) + "\n")
    return save_table(rows, "exp2_features")


def leakage_demonstration(X, y, Xv, yv):
    """What the result would look like if excluded columns were used. NOT eligible for selection."""
    train, valid = prospective_split()
    name = selection()["selected_model"]
    params = best_params()[name]
    extras = {"Approved features only": [], "+ country": ["country"], "+ previous_cancellations": ["previous_cancellations"],
              "+ deposit_type": ["deposit_type"],
              "+ customer_type": ["customer_type"],
              "+ all late columns": ["country", "previous_cancellations", "deposit_type", "customer_type", "assigned_room_type",
                                     "booking_changes", "required_car_parking_spaces", "total_of_special_requests"]}
    rows = []
    for label, columns in extras.items():
        pipe = build_pipeline(make_model(name, **params), NEEDS_SCALING[name])
        A, B = X, Xv
        if columns:
            A = X.assign(**{c: train[c].astype(str).to_numpy() for c in columns})
            B = Xv.assign(**{c: valid[c].astype(str).to_numpy() for c in columns})
            pipe.named_steps["preprocess"].transformers.append(
                ("late", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False), columns))
        scores = fast_scorer(pipe.fit(A, y))(B)
        metrics = all_metrics(yv, scores >= best_threshold(yv, scores)["threshold"], scores)
        rows.append({"features": label, **metrics})
        log_run("EXP-2-leakage-demo", name, evaluated_on="validation", hyperparameters=params, features=label, metrics=metrics,
                cost_per_1000=metrics["cost_per_1000"], interpretation="Demonstration only. Not eligible for selection.")
        print(label, round(metrics["roc_auc"], 4), metrics["total_cost"], flush=True)
    return save_table(rows, "exp2_leakage_demo")


def main():
    X, y, Xv, yv = load_xy()
    folds = time_folds(prospective_split()[0])
    table = compare_reducers(X, y, Xv, yv, folds)
    demo = leakage_demonstration(X, y, Xv, yv)
    plot(table, demo)


def plot(table, demo):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3), sharey=True)
    for ax, name in zip(axes, (LR, KNN)):
        part = table[table.model == name]
        bars = ax.barh([f"{f} ({c})" for f, c in zip(part["features"], part["columns_used"])], part["roc_auc"],
                       color=[KEPT if f == "All features" else "#8db9dc" for f in part["features"]], height=.6)
        for bar, value in zip(bars, part["roc_auc"]):
            ax.text(value + .005, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=8.5, color=INK)
        ax.set(title=name, xlabel="Validation ROC-AUC (0.5 is random)", xlim=(.5, .75))
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis(); axes[0].set_ylabel("Representation (columns used)")
    save(fig, "exp2_features")
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    bars = ax.barh(demo["features"], demo["roc_auc"], color=[KEPT] + ["#d9702b"] * (len(demo) - 1), height=.55)
    for bar, value in zip(bars, demo["roc_auc"]):
        ax.text(value + .005, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=8.5)
    ax.set(title="Leakage demonstration: ROC-AUC if late columns were allowed", xlabel="Validation ROC-AUC (0.5 is random)", xlim=(.5, 1))
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    save(fig, "exp2_leakage_demo")


if __name__ == "__main__":
    main()
