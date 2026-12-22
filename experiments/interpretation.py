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
from src.splitting import development_split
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
    return save_table(sorted(rows, key=lambda r: -r["cost_increase_per_1000"]), "permutation_importance")


def subgroup_errors(frame) -> pd.DataFrame:
    frame = frame.assign(lead_time_group=pd.cut(frame.lead_time, LEAD_BINS, labels=LEAD_LABELS).astype(str))
    rows = []
    for column in ("hotel", "market_segment", "customer_type", "lead_time_group", "is_repeated_guest"):
        for value, part in frame.groupby(column):
            m = all_metrics(part["actual"], part["flagged"])
            rows.append({"grouped_by": column, "group": value, "bookings": len(part),
                         "cancellation_rate": part["actual"].mean(), "flagged_share": part["flagged"].mean(),
                         "precision": m["precision"] if m["tp"] + m["fp"] else None, "recall": m["recall"],
                         "fp": m["fp"], "fn": m["fn"], "cost_per_1000": m["cost_per_1000"],
                         "never_flag_cost_per_1000": 1000 * part["actual"].mean(), "small_group": len(part) < SMALL_GROUP})
    return save_table(rows, "error_subgroups")


def example_cases(frame, threshold) -> pd.DataFrame:
    """One typical booking per outcome type, plus the booking closest to the threshold. No identities exist."""
    kinds = {"Correct flag (true positive)": (1, 1), "Unnecessary flag (false positive)": (0, 1),
             "Missed cancellation (false negative)": (1, 0), "Correctly not flagged (true negative)": (0, 0)}
    picks = []
    for name, (actual, flagged) in kinds.items():
        part = frame[(frame.actual == actual) & (frame.flagged == flagged)]
        picks.append(part.iloc[(part["score"] - part["score"].median()).abs().argsort().iloc[0]].to_dict() | {"case": name})
    nearest = frame.iloc[(frame["score"] - threshold).abs().argsort().iloc[0]]
    picks.append(nearest.to_dict() | {"case": "Closest to the threshold"})
    columns = ["case", "actual", "flagged", "score", "hotel", "lead_time", "arrival_date_month", "stays_in_weekend_nights",
               "stays_in_week_nights", "adults", "market_segment", "customer_type"]
    return save_table(pd.DataFrame(picks)[columns], "error_examples")


def flagged_blocks(valid, flagged) -> dict:
    """How many different reservations are behind the flags? Identical raw rows count as one block."""
    raw = [c for c in valid.columns if c not in ("row_id", "split")]
    part = valid.assign(right=(flagged == valid[config.TARGET]).to_numpy())[flagged == 1]
    blocks = part.groupby(raw, dropna=False).agg(rows=("right", "size"), right=("right", "first"))
    return {"flagged_rows": int(flagged.sum()), "distinct_blocks": len(blocks), "correct_blocks": int(blocks["right"].sum()),
            "largest_block": int(blocks["rows"].max()), "rows_in_blocks_of_10_or_more": int(blocks.loc[blocks["rows"] >= 10, "rows"].sum())}


def error_profile(frame, threshold) -> dict:
    kinds = np.select([(frame.actual == 1) & (frame.flagged == 1), (frame.actual == 0) & (frame.flagged == 1),
                       (frame.actual == 1)], ["true_positive", "false_positive", "false_negative"], "true_negative")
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
    _, valid = development_split()
    X, y = features_and_target(valid)
    importance = permutation_importance(score, threshold, X, y)
    log_run("INTERPRET-permutation", name, evaluated_on="validation", hyperparameters={"repeats": REPEATS},
            metrics=dict(zip(importance.feature, importance.cost_increase_per_1000)), interpretation="Association, not causation")
    scores = score(X)
    frame = X.assign(actual=y, score=scores, flagged=(scores >= threshold).astype(int))
    groups = subgroup_errors(frame)
    print(importance.round(4).to_string(), "\n", groups.round(3).to_string())
    profile = error_profile(frame, threshold) | {"flagged_blocks": flagged_blocks(valid, frame["flagged"].to_numpy())}
    (config.RESULTS / "error_profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(example_cases(frame, threshold).T.to_string(), "\n", json.dumps(profile, indent=1))

    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.barh([f.replace("stays_in_", "").replace("_", " ") for f in importance["feature"]], importance["cost_increase_per_1000"],
            xerr=importance["cost_increase_std"], color=KEPT, height=.6, error_kw=dict(ecolor=MUTED, lw=1.2))
    ax.axvline(0, color=INK, linewidth=.8); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set(title="Cost added when one input is shuffled", xlabel="Extra cost per 1,000 validation bookings (mean of 5 shuffles)")
    save(fig, "permutation_importance")

    part = groups[groups.grouped_by.isin(["hotel", "market_segment"]) & ~groups.small_group]
    fig, ax = plt.subplots(figsize=(6.8, 3.4)); rows = np.arange(len(part))
    ax.barh(rows - .19, part["never_flag_cost_per_1000"], .34, color="#c3ccd2", label="Never flag")
    ax.barh(rows + .19, part["cost_per_1000"], .34, color=CANCELLED, label="Selected model")
    ax.set_yticks(rows, [f"{g} (n={n:,})" for g, n in zip(part["group"], part["bookings"])]); ax.invert_yaxis()
    ax.set(title="Where the model lowers the cost", xlabel="Validation cost per 1,000 bookings"); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, "error_subgroups")


if __name__ == "__main__":
    main()
