"""Controlled diagnostic experiments of the audit. Development data only, one change at a time.

Feature decisions use the cross-validation columns (training year). Validation columns are shown as confirmation.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data_cleaning import clean_bookings, make_features
from src.data_loading import load_development
from src.metrics import all_metrics, best_threshold
from src.model_specs import LR, MODEL_ORDER, RF, SVM, make_model
from src.preprocessing import fast_scorer
from src.splitting import development_split, prospective_mask, time_folds
from src.tracking import log_run

OUT = config.ROOT / "reports" / "audit"
SETTINGS = {RF: {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 3, "max_features": "sqrt"}, LR: {"C": .1}}     # fixed for every comparison
NUMERIC = config.NUMERIC_FEATURES + config.BINARY_FEATURES
BLOCK = ["hotel", "lead_time", "arrival_date", "agent", "company", "market_segment"]


def pipeline(name, numeric, categorical, reducer=None, min_frequency=30, params=None):
    steps = [("prep", ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), numeric),
        ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("e", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency, sparse_output=False))]), categorical)]))]
    return Pipeline(steps + ([("reduce", reducer)] if reducer else []) + [("model", make_model(name, **(params or SETTINGS[name])))])


def load():
    """Cleaned rows with approved features AND the disputed raw columns, for restoring one at a time."""
    raw = clean_bookings(load_development())
    frame = make_features(raw).assign(**{c: raw[c].to_numpy() for c in raw.columns if c not in config.FEATURES})
    return frame[frame.split == "train"].reset_index(drop=True), frame[frame.split == "validation"].reset_index(drop=True)


def measure(y, s) -> dict:
    cost = best_threshold(y, s)["total_cost"]
    m = all_metrics(y, s >= np.inf, s)
    return {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"], "saving": 1 - cost / y.sum()}


def score_setup(name, numeric, categorical, train, valid, folds, **options) -> dict:
    """Mean over the three prospective folds, and the prospective validation cohort."""
    y, inner = train[config.TARGET].to_numpy(), []
    for past, future in folds:
        pipe = pipeline(name, numeric, categorical, **{k: (v() if k == "reducer" else v) for k, v in options.items()}).fit(train.iloc[past], y[past])
        inner.append(measure(y[future], pipe.predict_proba(train.iloc[future])[:, 1]))
    pipe = pipeline(name, numeric, categorical, **{k: (v() if k == "reducer" else v) for k, v in options.items()}).fit(train, y)
    outer = measure(valid[config.TARGET].to_numpy(), pipe.predict_proba(valid)[:, 1])
    return {**{f"cv_{k}": v for k, v in pd.DataFrame(inner).mean().items()}, **{f"validation_{k}": v for k, v in outer.items()}, "columns": pipe[:-1].transform(train.head(1)).shape[1]}


def features_ablation(train, valid, folds) -> pd.DataFrame:
    cat = config.CATEGORICAL_FEATURES
    setups = {"A. Strictest: no guest-profile, agent or company flags": (config.NUMERIC_FEATURES, cat, {}),
              "B. All approved features (corrected)": (NUMERIC, cat, {}), "Original set (with customer_type)": (NUMERIC, [*cat, "customer_type"], {}),
              "C. Best 30 encoded columns": (NUMERIC, cat, {"reducer": lambda: SelectKBest(f_classif, k=30)}), "D. PCA, 95% variance": (NUMERIC, cat, {"reducer": lambda: PCA(.95, svd_solver="full")})}
    for column in ("agent", "deposit_type", "country"):
        setups[f"E. B + {column}"] = (NUMERIC, [*cat, column], {})
    for column in ("total_of_special_requests", "adr", "days_in_waiting_list", "previous_cancellations", "previous_bookings_not_canceled"):
        setups[f"E. B + {column}"] = ([*NUMERIC, column], cat, {})
    for column in cat + NUMERIC:
        setups[f"B without {column}"] = ([c for c in NUMERIC if c != column], [c for c in cat if c != column], {})
    rows = []
    for label, (numeric, categorical, options) in setups.items():
        for name in (RF, LR):
            rows.append({"features": label, "model": name, "original_features": len(numeric) + len(categorical), **score_setup(name, numeric, categorical, train, valid, folds, **options)})
        print(label, {k: round(v, 3) for k, v in rows[-2].items() if isinstance(v, float)}, flush=True)
    return pd.DataFrame(rows)


def agent_folds(train) -> pd.DataFrame:
    """Does the travel-agent code help? Eight cutoffs inside the training year, so validation is not consulted."""
    y, rows = train[config.TARGET].to_numpy(), []
    options = {"agent yes/no flag (approved)": (config.CATEGORICAL_FEATURES, 30), "agent code, 30+ rows each": ([*config.CATEGORICAL_FEATURES, "agent"], 30),
               "agent code, 300+ rows each": ([*config.CATEGORICAL_FEATURES, "agent"], 300)}
    for cutoff in map(pd.Timestamp, ("2015-09-30", "2015-10-31", "2015-12-31", "2016-01-31", "2016-02-29", "2016-03-31", "2016-04-30", "2016-05-15")):
        past = (train.arrival_date <= cutoff).to_numpy()
        future = ((train.arrival_date > cutoff) & prospective_mask(train, cutoff)).to_numpy()
        for label, (categorical, minimum) in options.items():
            for name in (RF, LR):
                pipe = pipeline(name, NUMERIC, categorical, min_frequency=minimum).fit(train[past], y[past])
                rows.append({"cutoff": str(cutoff.date()), "input": label, "model": name, "training_rows": int(past.sum()), "scored_rows": int(future.sum()), **measure(y[future], pipe.predict_proba(train[future])[:, 1])})
    return pd.DataFrame(rows)


def encoding(train, valid, folds) -> pd.DataFrame:
    return pd.DataFrame([{"min_frequency": f, "model": n, **score_setup(n, NUMERIC, config.CATEGORICAL_FEATURES, train, valid, folds, min_frequency=f)} for f in (5, 30, 100, 500) for n in (RF, LR)])


def duplicates(train, valid) -> pd.DataFrame:
    """Train on all rows, on one row per block, or with block weights. Evaluate rows and blocks."""
    y, yv = train[config.TARGET].to_numpy(), valid[config.TARGET].to_numpy()
    size = train.groupby(BLOCK, dropna=False)["row_id"].transform("size").to_numpy()
    raw = [c for c in train.columns if c not in ("row_id", "split")]
    first, first_valid = ~train.duplicated(raw).to_numpy(), ~valid.duplicated(raw).to_numpy()
    rows = []
    for name in (RF, LR):
        for policy, rows_used, weight in (("Keep all rows", np.ones(len(train), bool), None), ("Drop identical rows", first, None), ("Weight 1/block size", np.ones(len(train), bool), 1 / size)):
            pipe = pipeline(name, NUMERIC, config.CATEGORICAL_FEATURES)
            pipe.fit(train[rows_used], y[rows_used], **({} if weight is None else {"model__sample_weight": weight[rows_used]}))
            s = pipe.predict_proba(valid)[:, 1]
            rows.append({"model": name, "training_policy": policy, "training_rows": int(rows_used.sum()), **{f"rows_{k}": v for k, v in measure(yv, s).items()},
                         **{f"identical_once_{k}": v for k, v in measure(yv[first_valid], s[first_valid]).items()}})
    return pd.DataFrame(rows)


def horizons(train, everyone) -> pd.DataFrame:
    """Move the cutoff. An earlier cutoff allows long lead times in a fully prospective cohort."""
    dev = pd.concat([train, everyone], ignore_index=True)
    rows = []
    for cutoff in map(pd.Timestamp, ("2015-12-31", "2016-02-29", "2016-04-30", "2016-06-30")):
        past, later = dev[dev.arrival_date <= cutoff], dev[dev.arrival_date > cutoff]
        status = pd.to_datetime(later.reservation_status_date)
        new = prospective_mask(later, cutoff)
        dead = (later[config.TARGET] == 1) & (status <= cutoff)
        for name in (RF, LR):
            pipe = pipeline(name, NUMERIC, config.CATEGORICAL_FEATURES).fit(past, past[config.TARGET])
            for cohort, mask in (("All later arrivals", new | ~new), ("Created after the cutoff", new), ("Created after, lead time over 90 days", new & (later.lead_time > 90)), ("Open at the cutoff", ~new & ~dead)):
                part = later[mask]
                rows.append({"cutoff": cutoff.date(), "model": name, "training_rows": len(past), "cohort": cohort, "bookings": len(part), "cancellation_rate": part[config.TARGET].mean(),
                             "longest_lead_time": int(part.lead_time.max()), "already_cancelled_rows_included": int((dead & mask).sum()), **measure(part[config.TARGET].to_numpy(), pipe.predict_proba(part)[:, 1])})
    return pd.DataFrame(rows)


def threshold_transfer(train, valid, folds, best) -> pd.DataFrame:
    """Honest cost: choose the threshold on one period, pay for it on the next."""
    y, yv, rows = train[config.TARGET].to_numpy(), valid[config.TARGET].to_numpy(), []
    for name in MODEL_ORDER:
        full = pipeline(name, NUMERIC, config.CATEGORICAL_FEATURES, params=best[name]).fit(train, y)
        s = fast_scorer(full)(valid)
        past, future = folds[1]                          # half-year model, scored on the following half year
        inner = pipeline(name, NUMERIC, config.CATEGORICAL_FEATURES, params=best[name]).fit(train.iloc[past], y[past])
        earlier = best_threshold(y[future], fast_scorer(inner)(train.iloc[future]))["threshold"]
        oracle, transferred = best_threshold(yv, s), all_metrics(yv, s >= earlier, s)
        rows.append({"model": name, "threshold_from_training_year": earlier, "threshold_from_validation": oracle["threshold"], "never_flag_cost": int(yv.sum()), "cost_with_validation_threshold": oracle["total_cost"],
                     "cost_with_earlier_threshold": transferred["total_cost"], "flagged_with_earlier_threshold": transferred["tp"] + transferred["fp"], "precision_with_earlier_threshold": transferred["precision"]})
        print("transfer", name, flush=True)
    return pd.DataFrame(rows)


def cost_ratios(predictions) -> pd.DataFrame:
    """Sensitivity only. The primary assumption stays FP = 2, FN = 1."""
    p = predictions[predictions.primary]
    y, rows = p.actual.to_numpy(), []
    for fp, fn in ((2, 1), (1, 1), (1, 2), (1, 3), (1, 5)):
        for name in MODEL_ORDER:
            order = np.argsort(-p[name].to_numpy(), kind="stable")
            s, t = p[name].to_numpy()[order], y[order]
            last = np.append(s[1:] != s[:-1], True)
            cost = (fn * (t.sum() - np.cumsum(t)) + fp * np.cumsum(1 - t))[last]
            baseline = min(fn * y.sum(), fp * (1 - y).sum())
            rows.append({"cost_fp": fp, "cost_fn": fn, "probability_needed": fp / (fp + fn), "model": name, "never_flag": fn * int(y.sum()), "always_flag": fp * int((1 - y).sum()),
                         "best_model_cost": int(min(cost.min(), fn * y.sum())), "saving_against_best_dummy": 1 - min(cost.min(), baseline) / baseline, "flagged_share": float((np.flatnonzero(last)[cost.argmin()] + 1) / len(y)) if cost.min() < fn * y.sum() else 0.0})
    return pd.DataFrame(rows)


def cost_ratio_view(table, selected) -> None:
    """Small table for the app: what the selected model saves under other cost assumptions."""
    rows = table[table.model == selected]
    view = [{"Unnecessary flag : missed cancellation": f"{r.cost_fp} : {r.cost_fn}" + (" (project assumption)" if (r.cost_fp, r.cost_fn) == (2, 1) else ""),
             "Flag pays off above": f"{r.probability_needed:.0%}", "Bookings flagged": r.flagged_share, "Saving": r.saving_against_best_dummy} for r in rows.itertuples()]
    (OUT / "cost_ratio_view.json").write_text(json.dumps(view, indent=2) + "\n")


def shift(train, everyone) -> pd.DataFrame:
    """How different are the later bookings? Total variation distance per input, and class prevalence."""
    new = everyone[prospective_mask(everyone, config.TRAIN_END)]
    rows = []
    for column in config.FEATURES:
        a, b = train[column], new[column]
        if column in ("lead_time",):
            bins = [-1, 7, 30, 90, 180, 10_000]
            a, b = pd.cut(a, bins).astype(str), pd.cut(b, bins).astype(str)
        p, q = a.value_counts(normalize=True), b.value_counts(normalize=True)
        rows.append({"feature": column, "share_of_bookings_that_moved": float(p.sub(q, fill_value=0).abs().sum() / 2)})
    return pd.DataFrame(rows).sort_values("share_of_bookings_that_moved", ascending=False)


def slices(train, everyone, predictions, thresholds) -> pd.DataFrame:
    """Ranking quality by hotel, month and lead time in the primary cohort."""
    frame = everyone.merge(predictions, on="row_id")
    frame = frame[frame.primary].assign(lead=lambda d: pd.cut(d.lead_time, [-1, 7, 30, 90, 180], labels=["0-7", "8-30", "31-90", "91-180"]).astype(str))
    rows = []
    for column in ("hotel", "arrival_date_month", "lead", "market_segment"):
        for value, part in frame.groupby(column):
            if len(part) < 200:
                continue
            for name in MODEL_ORDER:
                m = all_metrics(part.actual, part[name] >= thresholds[name], part[name])
                rows.append({"slice": column, "value": value, "model": name, "bookings": len(part), "cancellation_rate": part.actual.mean(), "roc_auc": m["roc_auc"], "cost_per_1000": m["cost_per_1000"], "never_flag_cost_per_1000": 1000 * part.actual.mean()})
    return pd.DataFrame(rows)


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n== {name}\n{frame.round(4).to_string(index=False)}", flush=True)
    for row in frame.to_dict("records"):
        log_run(f"AUDIT-{name}", str(row.get("model", "-")), evaluated_on="development", metrics={k: v for k, v in row.items() if isinstance(v, (int, float))},
                hyperparameters={k: v for k, v in row.items() if isinstance(v, str) and k != "model"}, interpretation="Audit diagnostic")


def main(stage):
    train, everyone = load()
    folds = time_folds(train)
    valid = everyone[prospective_mask(everyone, config.TRAIN_END)].reset_index(drop=True)
    if stage == "features":
        save("feature_ablation", features_ablation(train, valid, folds)); save("encoding_frequency", encoding(train, valid, folds)); save("agent_folds", agent_folds(train))
    elif stage == "data":
        save("duplicate_policies", duplicates(train, valid)); save("cutoff_horizons", horizons(train, everyone)); save("distribution_shift", shift(train, everyone))
    else:
        predictions = pd.read_csv(config.RESULTS / "validation_predictions.csv.gz")
        table = pd.read_csv(config.RESULTS / "validation_comparison.csv").query("setting == 'tuned' and threshold_rule == 'cost-optimal'").set_index("model")
        ratios = cost_ratios(predictions)
        save("cost_ratio_sensitivity", ratios)
        cost_ratio_view(ratios, json.loads((config.RESULTS / "selection.json").read_text())["selected_model"])
        save("slices", slices(train, everyone, predictions, table["threshold"]))
        save("threshold_transfer", threshold_transfer(train, valid, folds, json.loads((config.RESULTS / "best_params.json").read_text())))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models")
