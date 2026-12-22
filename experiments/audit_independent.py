"""Independent audit of the ORIGINAL implementation. Nothing is imported from src/ on purpose.

Everything is recomputed from the raw CSV and the saved original predictions with pandas and scikit-learn.
Rows with arrivals after 31 December 2016 are dropped immediately after parsing.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as sk

ROOT = Path(__file__).resolve().parents[1]
OUT, OLD = ROOT / "reports" / "audit", ROOT / "reports" / "audit" / "original_results"
CUTOFF = pd.Timestamp("2016-06-30")
MONTH = {pd.Timestamp(2000, i, 1).month_name(): i for i in range(1, 13)}
BLOCK = ["hotel", "created", "arrival", "agent", "company", "market_segment"]      # rooms requested together
ORIGINAL_FEATURES = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies", "is_repeated_guest",
                     "via_agent", "by_company", "hotel", "arrival_date_month", "meal", "market_segment", "distribution_channel",
                     "reserved_room_type", "customer_type"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Development rows, plus a stage table of every cleaning operation."""
    raw = pd.read_csv(ROOT / "data" / "raw" / "hotel_bookings.csv", keep_default_na=False, na_values=["", "NA"])
    raw["row_id"] = np.arange(len(raw))
    raw["arrival"] = pd.to_datetime(dict(year=raw.arrival_date_year, month=raw.arrival_date_month.map(MONTH), day=raw.arrival_date_day_of_month))
    dev = raw[raw.arrival <= "2016-12-31"].copy()
    del raw
    stages = [("Raw development rows", len(dev), dev.is_canceled.sum())]
    guests = dev.adults + dev.children.fillna(0) + dev.babies
    stages.append(("Removed: zero guests", -(guests == 0).sum(), -dev.is_canceled[guests == 0].sum()))
    dev = dev[guests > 0].copy()
    stages.append(("Rows after cleaning", len(dev), dev.is_canceled.sum()))
    for label, mask in (("Recoded: meal Undefined to SC (no rows lost)", dev.meal == "Undefined"),
                        ("Imputed later: children missing (no rows lost)", dev.children.isna()),
                        ("Imputed later: segment or channel Undefined (no rows lost)", (dev.market_segment == "Undefined") | (dev.distribution_channel == "Undefined")),
                        ("Kept: zero nights", (dev.stays_in_week_nights + dev.stays_in_weekend_nights) == 0), ("Kept: zero adults, with children", dev.adults == 0),
                        ("Kept: more than 10 adults", dev.adults > 10)):
        stages.append((label, mask.sum(), dev.is_canceled[mask].sum()))
    dev["meal"] = dev.meal.replace("Undefined", "SC")
    dev["via_agent"], dev["by_company"] = (dev.agent != "NULL").astype(int), (dev.company != "NULL").astype(int)
    dev["created"] = dev.arrival - pd.to_timedelta(dev.lead_time, unit="D")
    dev["outcome_date"] = pd.to_datetime(dev.reservation_status_date)
    return dev, pd.DataFrame(stages, columns=["stage", "rows", "cancellations"])


def recheck_metrics(valid: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Compare every reported validation metric with scikit-learn, from the saved scores."""
    rows = []
    for r in table[table.setting == "tuned"].itertuples():
        y, s, flag = valid.is_canceled, valid[r.model], valid[r.model] >= r.threshold
        tn, fp, fn, tp = sk.confusion_matrix(y, flag).ravel()
        mine = {"accuracy": sk.accuracy_score(y, flag), "precision": sk.precision_score(y, flag), "recall": sk.recall_score(y, flag), "f1": sk.f1_score(y, flag),
                "roc_auc": sk.roc_auc_score(y, s), "average_precision": sk.average_precision_score(y, s), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "total_cost": fn + 2 * fp}
        precision, recall, _ = sk.precision_recall_curve(y, s)
        rows.append({"model": r.model, "threshold_rule": r.threshold_rule, "largest_difference": max(abs(mine[k] - getattr(r, k)) for k in mine),
                     "pr_auc_trapezoid": sk.auc(recall, precision), "mean_score_cancelled": s[y == 1].mean(), "mean_score_kept": s[y == 0].mean()})
    return pd.DataFrame(rows)


def recheck_thresholds(valid, table) -> pd.DataFrame:
    """Try every possible threshold, including 'never' and 'always', with an independent loop."""
    y, rows = valid.is_canceled.to_numpy(), []
    for r in table[(table.setting == "tuned") & (table.threshold_rule == "cost-optimal")].itertuples():
        s = valid[r.model].to_numpy()
        costs = {np.inf: int(y.sum()), -np.inf: int(2 * (1 - y).sum())}
        kept, cancelled = np.sort(s[y == 0]), np.sort(s[y == 1])
        for t in np.unique(s):
            costs[t] = int(np.searchsorted(cancelled, t, "left") + 2 * (len(kept) - np.searchsorted(kept, t, "left")))
        rows.append({"model": r.model, "reported_cost": r.total_cost, "exhaustive_minimum": min(costs.values()), "thresholds_tried": len(costs)})
    return pd.DataFrame(rows)


def cohort_table(valid, flag) -> pd.DataFrame:
    """Split validation by what a hotel could still influence once the model existed (30 June 2016)."""
    already = (valid.is_canceled == 1) & (valid.outcome_date <= CUTOFF)
    new = valid.created > CUTOFF
    masks = {"All validation arrivals (original)": np.ones(len(valid), bool), "Already cancelled before the model existed": already,
             "Still open at the cutoff": ~already & ~new, "Created after the cutoff (prospective)": new}
    rows = []
    for name, m in masks.items():
        y, f = valid.is_canceled[m], flag[m]
        tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
        cost, never = int(y.sum()) - tp + 2 * fp, int(y.sum())
        rows.append({"cohort": name, "bookings": int(m.sum()), "cancellation_rate": y.mean(), "median_lead_time": valid.lead_time[m].median(), "flagged": int(f.sum()), "tp": tp, "fp": fp,
                     "cost": cost, "never_flag_cost": never, "saving": never - cost, "saving_share": 1 - cost / never})
    return pd.DataFrame(rows)


def shared_events(dev, valid, flag) -> dict:
    """Flagged cancellations that belong to a cancellation event also present in training."""
    key = ["hotel", "agent", "outcome_date"]
    training = dev[(dev.arrival <= CUTOFF) & (dev.is_canceled == 1)].groupby(key).size().rename("training_rows")
    hits = valid[flag & (valid.is_canceled == 1)].join(training, on=key)
    shared = hits[hits.training_rows.fillna(0) >= 5]
    biggest = shared.groupby(key).agg(flagged=("row_id", "size"), training=("training_rows", "max")).sort_values("flagged").iloc[-1]
    return {"flagged_cancellations": len(hits), "in_an_event_with_5_or_more_training_rows": len(shared), "largest_event_validation_rows": int(biggest.flagged),
            "largest_event_training_rows": int(biggest.training)}


def duplicate_table(dev) -> pd.DataFrame:
    raw = [c for c in dev.columns if c not in ("row_id", "arrival", "via_agent", "by_company", "created", "outcome_date")]
    train, valid = dev[dev.arrival <= CUTOFF], dev[dev.arrival > CUTOFF]
    patterns = dev.groupby(ORIGINAL_FEATURES, dropna=False).is_canceled.agg(["size", "mean"])
    seen = pd.MultiIndex.from_frame(valid[ORIGINAL_FEATURES].astype(str)).isin(pd.MultiIndex.from_frame(train[ORIGINAL_FEATURES].astype(str)))
    conflict = patterns[patterns["mean"].between(0, 1, inclusive="neither")]
    rows = [("Exact raw repeats beyond the first", dev.duplicated(raw).sum()), ("Identical features and target, beyond the first", dev.duplicated([*ORIGINAL_FEATURES, "is_canceled"]).sum()),
            ("Distinct feature patterns", len(patterns)), ("Patterns with both outcomes", len(conflict)), ("Rows in patterns with both outcomes", conflict["size"].sum()),
            ("Validation rows whose pattern occurs in training", seen.sum()), ("Validation rows with an unseen pattern", (~seen).sum()), ("Largest pattern (rows)", patterns["size"].max()),
            ("Rows in patterns of 10 or more", patterns.loc[patterns["size"] >= 10, "size"].sum())]
    return pd.DataFrame(rows, columns=["measure", "value"])


def outcome_dependence(dev) -> pd.DataFrame:
    """Within one block (same hotel, creation date, arrival, agent, company, segment) a value that was fixed at the
    request should not depend on who cancelled later. A large excess suggests the column was written afterwards."""
    block = dev.groupby(BLOCK)
    size, rate = block.is_canceled.transform("size"), block.is_canceled.transform("mean")
    mixed = dev[(size >= 5) & rate.between(0, 1, inclusive="neither")].assign(excess=lambda d: d.is_canceled - rate)
    rows = []
    for column in ["previous_cancellations", "deposit_type", "country", "total_of_special_requests", "customer_type", "adults", "children", "meal", "reserved_room_type",
                   "distribution_channel", "stays_in_week_nights", "stays_in_weekend_nights"]:
        part = mixed[mixed.groupby(BLOCK)[column].transform("nunique") > 1]
        excess = part.groupby(column).excess.agg(["size", "mean"]).query("size >= 100").sort_values("mean")
        rows.append({"column": column, "rows_compared": len(part), "highest_value": str(excess.index[-1]), "highest_excess": excess["mean"].iloc[-1],
                     "lowest_value": str(excess.index[0]), "lowest_excess": excess["mean"].iloc[0], "spread": excess["mean"].iloc[-1] - excess["mean"].iloc[0]})
    return pd.DataFrame(rows).sort_values("spread", ascending=False)


def block_customer_type(dev) -> pd.DataFrame:
    """By definition a room in a block of ten or more is linked to other bookings. Is it recorded that way?"""
    block = dev.groupby(BLOCK).agg(rows=("row_id", "size"), rate=("is_canceled", "mean"), transient=("customer_type", lambda s: (s == "Transient").mean()),
                                   transient_party=("customer_type", lambda s: (s == "Transient-Party").mean())).query("rows >= 10")
    block["outcome"] = np.select([block.rate <= .05, block.rate >= .95], ["block kept", "block cancelled"], "mixed")
    return block.groupby("outcome").agg(blocks=("rows", "size"), rows=("rows", "sum"), recorded_transient=("transient", "mean"), recorded_transient_party=("transient_party", "mean")).reset_index()


def value_by_cancellation_time(dev) -> pd.DataFrame:
    """If a value is fixed at the request, it cannot depend on how close to arrival the booking was cancelled.
    If it is updated as arrival approaches, late cancellations look like kept bookings and early ones do not."""
    size = dev.groupby(BLOCK).row_id.transform("size")
    groups = {"customer_type = Transient-Party, blocks of 10+": (dev.customer_type == "Transient-Party", size >= 10),
              "customer_type = Transient-Party, single bookings": (dev.customer_type == "Transient-Party", size == 1),
              "total_of_special_requests > 0": (dev.total_of_special_requests > 0, size > 0), "country is not PRT": (dev.country != "PRT", size > 0),
              "adults is not 2": (dev.adults != 2, size > 0)}
    before = pd.cut((dev.arrival - dev.outcome_date).dt.days, [-1, 7, 30, 60, 120, 240, 800], labels=["0-7", "8-30", "31-60", "61-120", "121-240", "over 240"])
    cancelled = dev.reservation_status == "Canceled"
    return pd.DataFrame([{"value": name, "kept bookings": value[scope & (dev.is_canceled == 0)].mean(),
                          **{f"cancelled {k} days before": v for k, v in value[scope & cancelled].groupby(before[scope & cancelled], observed=False).mean().items()}}
                         for name, (value, scope) in groups.items()])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev, stages = load()
    table, choice = pd.read_csv(OLD / "validation_comparison.csv"), json.loads((OLD / "selection.json").read_text())
    valid = dev[dev.arrival > CUTOFF].merge(pd.read_csv(OLD / "validation_predictions.csv.gz"), on="row_id", validate="one_to_one")
    assert (valid.actual == valid.is_canceled).all() and len(valid) == (dev.arrival > CUTOFF).sum()       # X, y and scores are aligned
    flag = (valid[choice["selected_model"]] >= choice["threshold"]).to_numpy()
    results = {"original_cleaning_stages": stages, "original_metric_recheck": recheck_metrics(valid, table), "original_threshold_recheck": recheck_thresholds(valid, table),
               "original_cohorts": cohort_table(valid, flag), "duplicate_audit": duplicate_table(dev), "outcome_dependence": outcome_dependence(dev), "block_customer_type": block_customer_type(dev),
               "value_by_cancellation_time": value_by_cancellation_time(dev)}
    for name, frame in results.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n== {name}\n{frame.round(4).to_string(index=False)}")
    pattern = valid.assign(flag=flag)[flag].groupby(ORIGINAL_FEATURES, dropna=False).agg(rows=("flag", "size"), rate=("is_canceled", "mean")).sort_values("rows", ascending=False)
    top = pattern.reset_index().head(20)
    top.to_csv(OUT / "original_largest_flagged_patterns.csv", index=False)
    facts = {"flagged_rows": int(flag.sum()), "distinct_flagged_patterns": len(pattern), "share_of_flagged_rows_in_20_largest_patterns": float(top["rows"].sum() / flag.sum()),
             "shared_cancellation_events": shared_events(dev, valid, flag), "dataset_sha256": hashlib.sha256((ROOT / "data/raw/hotel_bookings.csv").read_bytes()).hexdigest(),
             "final_test_evaluated": (ROOT / "reports/results/final_test/EVALUATION_LOCK.json").exists()}
    (OUT / "original_facts.json").write_text(json.dumps(facts, indent=2) + "\n")
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
