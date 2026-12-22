"""Experiment 3: validation curves that show underfitting and overfitting, with time-aware CV."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import best_params, load_xy, save_table
from src import config
from src.model_specs import DT, KNN, LR, RF
from src.plotting import MUTED, TRAIN_COLOR, VALID_COLOR, save
from src.splitting import development_split, time_folds
from src.tracking import log_run
from src.tuning import evaluate_config, evaluate_knn_grid

# One parameter moves, everything else stays fixed at a plain setting.
SWEEPS = {
    DT: ("max_depth", [1, 2, 3, 4, 6, 8, 10, 14, 18, 24, 30], {}),
    KNN: ("k", [1, 3, 5, 9, 15, 31, 51, 101, 201, 401, 801], {"weights": "uniform"}),
    RF: ("max_depth", [1, 2, 4, 6, 8, 10, 14, 18, 24], {"n_estimators": 100}),
    LR: ("C", [1e-5, 1e-4, 1e-3, 1e-2, .1, 1, 10, 100], {}),
}


def diagnose(table: pd.DataFrame) -> pd.DataFrame:
    """Mark each setting relative to the best CV score: left of it underfits, a widening gap overfits."""
    table = table.assign(gap=table["train_auc"] - table["cv_auc"])
    best = table.loc[table["cv_auc"].idxmax()]
    simpler = (-table["value"] < -best["value"]) if table["model"].iloc[0] == KNN else (table["value"] < best["value"])
    region = np.where(table["value"] == best["value"], "best CV score",
                      np.where(simpler, "simpler than best", "more complex than best"))
    return table.assign(region=region)


def main():
    X, y, _, _ = load_xy()
    folds = time_folds(development_split()[0]["arrival_date"])
    tables = []
    for name, (parameter, values, fixed) in SWEEPS.items():
        configs = [{parameter: v, **fixed} for v in values]
        shared = evaluate_knn_grid(configs, X, y, folds) if name == KNN else {}
        rows = []
        for value, params in zip(values, configs):
            result = pd.DataFrame(shared.get(json.dumps(params)) or evaluate_config(name, params, X, y, folds))
            means = result.drop(columns="fold").mean().to_dict()
            rows.append({"model": name, "parameter": parameter, "value": value, **means, "cv_auc_std": result["cv_auc"].std()})
            log_run("EXP-3-curves", name, evaluated_on="cross-validation", hyperparameters=params, metrics=means,
                    runtime=result["seconds"].sum(), cost_per_1000=means["cv_cost_per_1000"])
        tables.append(diagnose(pd.DataFrame(rows)))
        print(tables[-1][["model", "value", "train_auc", "cv_auc", "gap", "region"]].round(3).to_string(), flush=True)
    curves = save_table(pd.concat(tables), "exp3_curves")

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.6), sharey=True)
    for ax, (name, (parameter, _, _)) in zip(axes.ravel(), SWEEPS.items()):
        part = curves[curves.model == name]
        ax.plot(part["value"], part["train_auc"], color=TRAIN_COLOR, marker="o", markersize=5, label="Training")
        ax.plot(part["value"], part["cv_auc"], color=VALID_COLOR, marker="o", markersize=5, label="Later months (CV)")
        ax.fill_between(part["value"], part["cv_auc"] - part["cv_auc_std"], part["cv_auc"] + part["cv_auc_std"],
                        color=VALID_COLOR, alpha=.12, linewidth=0)
        ax.axvline(part.loc[part["cv_auc"].idxmax(), "value"], color=MUTED, linestyle=(0, (6, 4)), linewidth=1.3)
        if name in (KNN, LR):
            ax.set_xscale("log")
            ax.minorticks_off()
        if name == KNN:
            ax.invert_xaxis(); ax.set_xticks([1, 5, 15, 51, 201, 801], ["1", "5", "15", "51", "201", "801"])
        note = {KNN: "K (small K = complex)", LR: "C (large C = weak regularisation)"}.get(name, parameter + " (deeper = complex)")
        ax.set(title=name, xlabel=note, ylabel="ROC-AUC")
    axes[1, 1].legend(loc="lower right")
    save(fig, "exp3_curves")

    # Default vs tuned on validation, each at its own cost-optimal threshold.
    table = pd.read_csv(config.RESULTS / "validation_comparison.csv")
    table = table[table.setting.isin(["default", "tuned"]) & (table.threshold_rule == "cost-optimal")]
    save_table(table[["model", "setting", "params", "train_roc_auc", "roc_auc", "average_precision", "cost_per_1000"]],
               "exp3_default_vs_tuned")
    print(table[["model", "setting", "roc_auc", "cost_per_1000"]].round(3).to_string(), "\n", best_params())


if __name__ == "__main__":
    main()
