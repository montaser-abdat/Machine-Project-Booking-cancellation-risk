"""Fit every candidate on the training period, choose thresholds on validation, apply rule D7."""
import json
import time

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_cleaning import features_and_target
from src.metrics import all_metrics, best_threshold
from src.model_specs import (DEFAULTS, NEEDS_SCALING, REFERENCE_THRESHOLD, SIMPLICITY_ORDER, SVM,
                             dummy_policies, make_model)
from src.preprocessing import build_pipeline, risk_scores
from src.splitting import development_split, prospective_mask
from src.tracking import log_run
from src.tuning import sample_rows

COST_TOLERANCE = 0.01                       # decision D7: within 1 % of the lowest cost counts as tied
CANDIDATES = config.ARTIFACTS / "candidates"
PREDICTIONS = config.RESULTS / "validation_predictions.csv.gz"


def choose_model(costs: dict[str, float]) -> str:
    """Lowest cost wins. Among near-ties the simplest model wins."""
    limit = min(costs.values()) * (1 + COST_TOLERANCE)
    return next(name for name in SIMPLICITY_ORDER if name in costs and costs[name] <= limit)


def evaluate_candidate(name, setting, params, train, valid) -> tuple[list[dict], np.ndarray]:
    (X, y), (Xv, yv) = features_and_target(train), features_and_target(valid)
    start = time.perf_counter()
    pipe = build_pipeline(make_model(name, **params), NEEDS_SCALING[name]).fit(X, y)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    scores = risk_scores(pipe, Xv)
    infer_seconds = time.perf_counter() - start
    check = sample_rows(np.arange(len(X)), 10_000)
    train_metrics = all_metrics(y[check], np.zeros(len(check), int), risk_scores(pipe, X.iloc[check]))
    rows = []
    for rule, threshold in (("reference", REFERENCE_THRESHOLD[name]), ("cost-optimal", best_threshold(yv, scores)["threshold"])):
        metrics = all_metrics(yv, scores >= threshold, scores)
        rows.append({"model": name, "setting": setting, "threshold_rule": rule, "threshold": threshold, **metrics,
                     "train_roc_auc": train_metrics["roc_auc"], "fit_seconds": fit_seconds,
                     "inference_ms_per_1000": 1e6 * infer_seconds / len(Xv), "params": json.dumps(params)})
        log_run("EXP-3-validation", name, evaluated_on="validation", hyperparameters={**params, "threshold": threshold},
                metrics=metrics, runtime=fit_seconds + infer_seconds, cost_per_1000=metrics["cost_per_1000"],
                interpretation=f"{setting} settings, {rule} threshold")
    if setting == "tuned":
        CANDIDATES.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, CANDIDATES / f"{name.split()[0].lower()}.joblib", compress=3)
    return rows, scores


def day_bootstrap(valid, decisions: dict[str, np.ndarray], reference: str, repeats=2000) -> pd.DataFrame:
    """95 % interval of the cost difference to `reference`. Whole arrival days are resampled."""
    y = valid[config.TARGET].to_numpy()
    cost = pd.DataFrame({n: config.COST_FALSE_POSITIVE * ((d == 1) & (y == 0))
                         + config.COST_FALSE_NEGATIVE * ((d == 0) & (y == 1)) for n, d in decisions.items()})
    daily = cost.groupby(valid["arrival_date"].to_numpy()).agg(["sum", "size"])
    size = daily[(cost.columns[0], "size")].to_numpy()
    draws = np.random.default_rng(config.SEED).integers(0, len(daily), (repeats, len(daily)))
    rows = []
    for name in decisions:
        difference = (daily[(name, "sum")] - daily[(reference, "sum")]).to_numpy()
        boot = 1000 * difference[draws].sum(axis=1) / size[draws].sum(axis=1)
        rows.append({"policy": name, "compared_with": reference,
                     "cost_difference_per_1000": 1000 * difference.sum() / size.sum(),
                     "ci_low": np.quantile(boot, .025), "ci_high": np.quantile(boot, .975)})
    return pd.DataFrame(rows)


def subset_checks(valid, decisions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Cost on bookings created after the cutoff, and with repeated identical rows removed."""
    y = valid[config.TARGET].to_numpy()
    raw = [c for c in valid.columns if c not in ("row_id", "split")]
    masks = {"All validation bookings": np.ones(len(valid), bool),
             "Prospective: created after 30 June 2016": prospective_mask(valid, config.TRAIN_END).to_numpy(),
             "Identical rows counted once": ~valid.duplicated(raw).to_numpy()}
    return pd.DataFrame([{"subset": s, "policy": n, "bookings": int(m.sum()), "cancellation_rate": y[m].mean(),
                          **{k: v for k, v in all_metrics(y[m], d[m]).items()
                             if k in ("precision", "recall", "total_cost", "cost_per_1000")}}
                         for s, m in masks.items() for n, d in decisions.items()])


def main():
    train, valid = development_split()
    yv = valid[config.TARGET].to_numpy()
    best = json.loads((config.RESULTS / "best_params.json").read_text())
    rows, tuned_scores = [], {}
    for name in SIMPLICITY_ORDER:
        for setting, params in (("default", DEFAULTS[name]), ("tuned", best[name])):
            found, scores = evaluate_candidate(name, setting, params, train, valid)
            rows += found
            print(name, setting, round(found[1]["roc_auc"], 4), found[1]["total_cost"], flush=True)
            if setting == "tuned":
                tuned_scores[name] = scores
    X, y = features_and_target(train)
    decisions = {}
    for name, dummy in dummy_policies().items():
        decisions[name] = dummy.fit(X, y).predict(valid[config.TARGET].to_frame())
        metrics = all_metrics(yv, decisions[name])
        rows.append({"model": name, "setting": "baseline", "threshold_rule": "none", **metrics, "params": "{}"})
        log_run("EXP-3-validation", name, evaluated_on="validation", metrics=metrics, features="none",
                cost_per_1000=metrics["cost_per_1000"], interpretation="Baseline policy")
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS / "validation_comparison.csv", index=False)
    pd.DataFrame({"row_id": valid["row_id"], "actual": yv, **tuned_scores}).to_csv(PREDICTIONS, index=False)

    final = table[(table.setting == "tuned") & (table.threshold_rule == "cost-optimal")].set_index("model")
    selected = choose_model(final["total_cost"].to_dict())
    never = "Dummy: never flag"
    model_wins = final.loc[selected, "total_cost"] < all_metrics(yv, decisions[never])["total_cost"]
    decisions = {never: decisions[never], **{n: (s >= final.loc[n, "threshold"]).astype(int)
                                             for n, s in tuned_scores.items()}}
    day_bootstrap(valid, decisions, never).to_csv(config.RESULTS / "validation_cost_intervals.csv", index=False)
    day_bootstrap(valid, decisions, selected).to_csv(config.RESULTS / "validation_cost_vs_selected.csv", index=False)
    subset_checks(valid, decisions).to_csv(config.RESULTS / "validation_subsets.csv", index=False)
    lowest = final["total_cost"].idxmin()
    choice = {"selected_model": selected, "beats_never_flag": bool(model_wins), "lowest_cost_model": lowest,
              "tolerance": COST_TOLERANCE, "threshold": final.loc[selected, "threshold"], "params": best[selected],
              "validation_cost": {n: int(c) for n, c in final["total_cost"].items()},
              "within_tolerance": [n for n, c in final["total_cost"].items()
                                   if c <= final["total_cost"].min() * (1 + COST_TOLERANCE)]}
    (config.RESULTS / "selection.json").write_text(json.dumps(choice, indent=2) + "\n")
    log_run("SELECTION", selected, evaluated_on="validation", hyperparameters=best[selected],
            cost_per_1000=final.loc[selected, "cost_per_1000"], interpretation=json.dumps(choice["within_tolerance"]))
    print(json.dumps(choice, indent=2))


if __name__ == "__main__":
    main()
