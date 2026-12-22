"""Experiment 1: does scaling matter for distance-based models?"""
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import load_xy, save_table
from src import config
from src.metrics import all_metrics, best_threshold
from src.model_specs import DT, KNN, REFERENCE_THRESHOLD, SVM, make_model
from src.plotting import KEPT, save
from src.models.knn_scratch import KNNScratch
from src.preprocessing import build_pipeline, build_preprocessor, fast_scorer
from src.tracking import log_run
from src.splitting import development_split, time_folds
from src.tuning import SVM_TUNING_ROWS, evaluate_config, sample_rows

# The decision tree is a negative control: splits depend on order, so scaling should not change it.
MODELS = [(KNN, {"k": 5}), (KNN, {"k": 15}), (KNN, {"k": 51}), (SVM, {"C": 1, "gamma": "scale"}),
          (DT, {"max_depth": 8, "min_samples_leaf": 50})]


def distance_share(X) -> list[dict]:
    """Share of the average squared distance that each input contributes (proportional to its variance)."""
    rows = []
    for scaled in (False, True):
        prep = build_preprocessor(scale=scaled).fit(X)
        variance = prep.transform(X).var(axis=0)
        names = prep.get_feature_names_out()
        lead = variance[list(names).index("lead_time")]
        numeric = variance[[i for i, n in enumerate(names) if n in config.NUMERIC_FEATURES]].sum()
        rows.append({"version": "scaled" if scaled else "raw", "lead_time_share": lead / variance.sum(),
                     "other_numeric_share": (numeric - lead) / variance.sum(),
                     "categorical_and_binary_share": (variance.sum() - numeric) / variance.sum()})
    return rows


def main():
    X, y, Xv, yv = load_xy()
    sample = sample_rows(np.arange(len(X)), SVM_TUNING_ROWS)
    cv = time_folds(development_split()[0])
    rows = []
    for name, params in MODELS:
        for scaled in (False, True):
            use = sample if name == SVM else np.arange(len(X))      # same rows for both versions
            pipe = build_pipeline(make_model(name, **params), scale=scaled).fit(X.iloc[use], y[use])
            scores = fast_scorer(pipe)(Xv)
            metrics = all_metrics(yv, scores > REFERENCE_THRESHOLD[name], scores)
            folds = evaluate_config(name, params, X, y, cv, scale=scaled)
            row = {"model": name, "setting": " ".join(f"{k}={v}" for k, v in params.items()),
                   "version": "scaled" if scaled else "raw", "training_rows": len(use),
                   "cv_roc_auc": np.mean([f["cv_auc"] for f in folds]), **metrics,
                   "min_cost_per_1000": 1000 * best_threshold(yv, scores)["total_cost"] / len(yv)}
            rows.append(row)
            log_run("EXP-1-scaling", name, evaluated_on="validation", hyperparameters=params, metrics=metrics,
                    preprocessing=row["version"], cost_per_1000=row["min_cost_per_1000"])
            print(row["model"], row["setting"], row["version"], round(row["roc_auc"], 4), round(row["min_cost_per_1000"], 1), flush=True)
    # Explanation check: is the unscaled KNN simply a lead-time model?
    lead, lead_valid = X[["lead_time"]].to_numpy(float), Xv[["lead_time"]].to_numpy(float)
    only = KNNScratch(k=51).fit(lead, y).predict_proba(lead_valid)[:, 1]
    save_table([{"model": "KNN, K=51, lead time only", "roc_auc": all_metrics(yv, only > .5, only)["roc_auc"]}], "exp1_lead_time_only")
    table = save_table(rows, "exp1_scaling")
    share = save_table(distance_share(X), "exp1_distance_share")
    print(share)

    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 3), gridspec_kw={"width_ratios": [1.5, 1]})
    labels = {"C=1 gamma=scale": "SVM (RBF)", "max_depth=8 min_samples_leaf=50": "Decision tree\n(control)"}
    pivot = table.assign(name=[labels.get(s, "KNN, " + s.replace("k", "K")) for s in table["setting"]])
    for shift, version, color in ((-.19, "raw", "#9fb4c4"), (.19, "scaled", KEPT)):
        part = pivot[pivot.version == version]
        bars = left.bar(np.arange(len(part)) + shift, part["roc_auc"], .34, color=color, label=version)
        for bar, value in zip(bars, part["roc_auc"]):
            left.text(bar.get_x() + bar.get_width() / 2, value + .004, f"{value:.3f}", ha="center", fontsize=7.5)
    left.set(title="Validation ROC-AUC (0.5 is random)", ylim=(.5, .75), ylabel="ROC-AUC")
    left.set_xticks(range(len(part)), part["name"], fontsize=8.5); left.grid(axis="x", visible=False)
    left.legend(ncol=2, loc="upper left")
    bottom = np.zeros(2)
    for column, color, name in (("lead_time_share", "#d9702b", "Lead time"), ("other_numeric_share", "#1a9c82", "Other numbers"),
                                ("categorical_and_binary_share", KEPT, "Categories")):
        right.bar(share["version"], share[column], .45, bottom=bottom, color=color, edgecolor="white", linewidth=1.5, label=name)
        bottom += share[column].to_numpy()
    right.set(title="Who decides the distance?", ylabel="Share of squared distance", ylim=(0, 1))
    right.grid(axis="x", visible=False); right.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3, fontsize=8, columnspacing=1)
    save(fig, "exp1_scaling")


if __name__ == "__main__":
    main()
