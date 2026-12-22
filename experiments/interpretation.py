"""Permutation importance and error analysis of the selected model on validation bookings."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import chosen_threshold, fast_scorer, load_candidate, save_table, selection
from src import config
from src.data_cleaning import features_and_target
from src.eda import LEAD_BINS, LEAD_LABELS
from src.metrics import all_metrics
from src.plotting import CANCELLED, INK, KEPT, MUTED, save
from src.splitting import prospective_split
from src.tracking import log_run

REPEATS = 5
SMALL_GROUP = 300


def permutation_importance(score, threshold, X, y) -> pd.DataFrame:
    """Shuffle one ORIGINAL input at a time, so one-hot columns stay together and names stay readable."""
    base = score(X)
    base = all_metrics(y, base >= threshold, base)
    rng, rows = np.random.default_rng(config.SEED), []
    for feature in config.FEATURES:
        cost, auc = [], []
        for _ in range(REPEATS):
            shuffled = X.copy()
            shuffled[feature] = rng.permutation(X[feature].to_numpy())
            scores = score(shuffled)
            m = all_metrics(y, scores >= threshold, scores)
            cost.append(m["cost_per_1000"] - base["cost_per_1000"]); auc.append(base["roc_auc"] - m["roc_auc"])
        rows.append({"feature": feature, "cost_increase_per_1000": np.mean(cost), "cost_increase_std": np.std(cost, ddof=1),
                     "roc_auc_drop": np.mean(auc), "roc_auc_drop_std": np.std(auc, ddof=1)})
    return save_table(sorted(rows, key=lambda r: -r["roc_auc_drop"]), "permutation_importance")


def subgroup_errors(frame) -> pd.DataFrame:
    """The operating threshold flags almost nobody, so errors are studied on the riskiest tenth of bookings."""
    frame = frame.assign(lead_time_group=pd.cut(frame.lead_time, LEAD_BINS, labels=LEAD_LABELS).astype(str))
    rows = []
    for column in ("hotel", "market_segment", "lead_time_group", "is_repeated_guest"):
        for value, part in sorted(frame.groupby(column), key=lambda g: LEAD_LABELS.index(g[0]) if column == "lead_time_group" else str(g[0])):
            top = all_metrics(part["actual"], part["riskiest_tenth"], part["score"])
            rows.append({"grouped_by": column, "group": value, "bookings": len(part), "cancellation_rate": part["actual"].mean(), "roc_auc": top["roc_auc"],
                         "share_in_riskiest_tenth": part["riskiest_tenth"].mean(), "precision_riskiest_tenth": top["precision"] if top["tp"] + top["fp"] else None,
                         "recall_riskiest_tenth": top["recall"], "flagged_at_threshold": int(part["flagged"].sum()), "small_group": len(part) < SMALL_GROUP})
    return save_table(rows, "error_subgroups")


def example_cases(frame, threshold) -> pd.DataFrame:
    """One typical booking per outcome type in and outside the riskiest tenth. The data holds no identities."""
    kinds = {"High score, cancelled": (1, 1), "High score, but kept": (0, 1), "Low score, but cancelled": (1, 0), "Low score, kept": (0, 0)}
    picks = []
    for name, (actual, risky) in kinds.items():
        part = frame[(frame.actual == actual) & (frame.riskiest_tenth == risky)]
        picks.append(part.iloc[(part["score"] - part["score"].median()).abs().argsort().iloc[0]].to_dict() | {"case": name})
    picks.append(frame.iloc[(frame["score"] - threshold).abs().argsort().iloc[0]].to_dict() | {"case": "Closest to the review threshold"})
    columns = ["case", "actual", "flagged", "score", "hotel", "lead_time", "arrival_date_month", "stays_in_weekend_nights",
               "stays_in_week_nights", "adults", "market_segment"]
    return save_table(pd.DataFrame(picks)[columns], "error_examples")


def flagged_blocks(valid, flagged) -> dict:
    """How many different reservations are behind the flags? Identical raw rows count as one block."""
    raw = [c for c in valid.columns if c not in ("row_id", "split")]
    part = valid.assign(right=(flagged == valid[config.TARGET]).to_numpy())[flagged == 1]
    blocks = part.groupby(raw, dropna=False).agg(rows=("right", "size"), right=("right", "first"))
    return {"flagged_rows": int(flagged.sum()), "distinct_blocks": len(blocks), "correct_blocks": int(blocks["right"].sum()),
            "largest_block": int(blocks["rows"].max()), "rows_in_blocks_of_10_or_more": int(blocks.loc[blocks["rows"] >= 10, "rows"].sum())}


def error_profile(frame, threshold) -> dict:
    risky = frame.riskiest_tenth == 1
    kinds = np.select([(frame.actual == 1) & risky, (frame.actual == 0) & risky, frame.actual == 1],
                      ["high_score_cancelled", "high_score_kept", "low_score_cancelled"], "low_score_kept")
    profile = {}
    for kind, part in frame.groupby(kinds):
        profile[kind] = {"bookings": len(part), "median_lead_time": float(part.lead_time.median()),
                         "share_groups_segment": float((part.market_segment == "Groups").mean()),
                         "share_online_ta": float((part.market_segment == "Online TA").mean()),
                         "share_city_hotel": float((part.hotel == "City Hotel").mean())}
    near = frame[(frame.score - threshold).abs() <= .05]
    profile["near_threshold_0.05"] = {"bookings": len(near), "cancellation_rate": float(near.actual.mean())}
    return profile


def main():
    name = selection()["selected_model"]
    score, threshold = fast_scorer(load_candidate(name)), chosen_threshold(name)
    _, valid = prospective_split()
    X, y = features_and_target(valid)
    importance = permutation_importance(score, threshold, X, y)
    log_run("INTERPRET-permutation", name, evaluated_on="validation", hyperparameters={"repeats": REPEATS},
            metrics=dict(zip(importance.feature, importance.cost_increase_per_1000)), interpretation="Association, not causation")
    scores = score(X)
    frame = X.assign(actual=y, score=scores, flagged=(scores >= threshold).astype(int),
                     riskiest_tenth=(scores >= pd.read_csv(config.RESULTS / "score_groups.csv")["score_low"].iloc[-1]).astype(int))
    groups = subgroup_errors(frame)
    print(importance.round(4).to_string(), "\n", groups.round(3).to_string())
    profile = error_profile(frame, threshold) | {"flagged_blocks": flagged_blocks(valid, frame["flagged"].to_numpy())}
    (config.RESULTS / "error_profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(example_cases(frame, threshold).T.to_string(), "\n", json.dumps(profile, indent=1))

    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    ax.barh([f.replace("stays_in_", "").replace("_", " ") for f in importance["feature"]], importance["roc_auc_drop"],
            xerr=importance["roc_auc_drop_std"], color=KEPT, height=.6, error_kw=dict(ecolor=MUTED, lw=1.2))
    ax.axvline(0, color=INK, linewidth=.8); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set(title="Ranking quality lost when one input is shuffled", xlabel="Drop in validation ROC-AUC (mean of 5 shuffles)")
    save(fig, "permutation_importance")

    part = groups[groups.grouped_by.isin(["hotel", "market_segment", "lead_time_group"]) & ~groups.small_group]
    names = [f"{g}{' days' if c == 'lead_time_group' else ''} (n={n:,})" for c, g, n in zip(part["grouped_by"], part["group"], part["bookings"])]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 3.8), sharey=True)
    for ax, column, color, title, form in ((left, "cancellation_rate", CANCELLED, "Cancelled", "{:.0%}"), (right, "roc_auc", KEPT, "Model ROC-AUC (dashed: random)", "{:.2f}")):
        bars = ax.barh(names, part[column], color=color, height=.6)
        for bar, value in zip(bars, part[column]):
            ax.text(value + .008, bar.get_y() + bar.get_height() / 2, form.format(value), va="center", fontsize=8.5)
        ax.set(title=title, xlim=(0, part[column].max() * 1.15)); ax.grid(axis="y", visible=False)
    right.axvline(.5, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.3); left.invert_yaxis()
    save(fig, "error_subgroups")


if __name__ == "__main__":
    main()
