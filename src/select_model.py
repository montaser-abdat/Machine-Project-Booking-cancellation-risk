"""Fit every candidate on the training period, choose thresholds on the prospective validation cohort,
then apply the selection rule D13."""
import json
import time

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_cleaning import features_and_target, make_features
from src.metrics import all_metrics, best_threshold
from src.model_specs import (DEFAULTS, NEEDS_SCALING, REFERENCE_THRESHOLD, MODEL_ORDER, dummy_policies,
                             make_model)
from src.preprocessing import build_pipeline, fast_scorer, risk_scores
from src.splitting import development_split, prospective_mask, prospective_split
from src.tracking import log_run
from src.tuning import RANK_BY, sample_rows

COST_TOLERANCE = 0.01                       # decision D13: within 1 % of the lowest cost counts as tied
CANDIDATES = config.ARTIFACTS / "candidates"
PREDICTIONS = config.RESULTS / "validation_predictions.csv.gz"


def choose_model(costs: dict[str, float], cv_ranking: dict[str, float]) -> str:
    """Lowest validation cost wins. Near-ties are decided by the cross-validated average precision,
    which was measured inside the training year and is therefore independent of validation."""
    limit = min(costs.values()) * (1 + COST_TOLERANCE)
    return max((name for name in costs if costs[name] <= limit), key=lambda name: cv_ranking[name])


def evaluate_candidate(name, setting, params, train, valid) -> tuple[list[dict], np.ndarray, object]:
    (X, y), (Xv, yv) = features_and_target(train), features_and_target(valid)
    start = time.perf_counter()
    pipe = build_pipeline(make_model(name, **params), NEEDS_SCALING[name]).fit(X, y)
    fit_seconds = time.perf_counter() - start
    timed = Xv.head(2000)
    start = time.perf_counter()
    risk_scores(pipe, timed)
    infer_seconds = time.perf_counter() - start
    score = fast_scorer(pipe)
    scores = score(Xv)
    check = sample_rows(np.arange(len(X)), 10_000)
    train_metrics = all_metrics(y[check], np.zeros(len(check), int), score(X.iloc[check]))
    rows = []
    for rule, threshold in (("reference", REFERENCE_THRESHOLD[name]), ("cost-optimal", best_threshold(yv, scores)["threshold"])):
        metrics = all_metrics(yv, scores >= threshold, scores)
        rows.append({"model": name, "setting": setting, "threshold_rule": rule, "threshold": threshold, **metrics,
                     "train_roc_auc": train_metrics["roc_auc"], "fit_seconds": fit_seconds,
                     "inference_ms_per_1000": 1e6 * infer_seconds / len(timed), "params": json.dumps(params)})
        log_run("EXP-3-validation-v2", name, evaluated_on="validation", hyperparameters={**params, "threshold": threshold},
                metrics=metrics, runtime=fit_seconds + infer_seconds, cost_per_1000=metrics["cost_per_1000"],
                interpretation=f"{setting} settings, {rule} threshold")
    if setting == "tuned":
        CANDIDATES.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, CANDIDATES / f"{name.split()[0].lower()}.joblib", compress=3)
    return rows, scores, score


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


def cohort_masks(train, valid) -> dict[str, np.ndarray]:
    """Views of ALL validation arrivals. Outcome dates are used here only to describe the cohorts."""
    known = (valid[config.TARGET] == 1) & (pd.to_datetime(valid["reservation_status_date"]) <= config.TRAIN_END)
    new = prospective_mask(valid, config.TRAIN_END)
    raw = [c for c in valid.columns if c not in ("row_id", "split")]
    seen = pd.MultiIndex.from_frame(make_features(valid).astype(str)).isin(pd.MultiIndex.from_frame(make_features(train).astype(str)))
    masks = {"Created after the cutoff (primary)": new, "Primary, pattern seen in training": new & seen, "Primary, new pattern": new & ~seen,
             "Primary, identical rows counted once": new & ~valid.duplicated(raw), "Open at the cutoff": ~new & ~known,
             "Already cancelled at the cutoff": known, "All validation arrivals": pd.Series(True, index=valid.index)}
    return {name: np.asarray(mask) for name, mask in masks.items()}


def cohort_results(train, valid, scores: dict[str, np.ndarray], thresholds: dict[str, float]) -> pd.DataFrame:
    y, rows = valid[config.TARGET].to_numpy(), []
    for cohort, mask in cohort_masks(train, valid).items():
        for name, s in scores.items():
            both = 0 < y[mask].sum() < mask.sum()
            metrics = all_metrics(y[mask], s[mask] >= thresholds[name], s[mask] if both else None)
            rows.append({"cohort": cohort, "model": name, "bookings": int(mask.sum()), "cancellation_rate": y[mask].mean(), **metrics,
                         "never_flag_cost_per_1000": 1000 * y[mask].mean(), "saving": 1 - metrics["total_cost"] / max(y[mask].sum(), 1)})
    return pd.DataFrame(rows)


def main():
    train, valid = prospective_split()
    everyone = development_split()[1]                 # all validation arrivals, only for the cohort table
    X_all = make_features(everyone)
    yv = valid[config.TARGET].to_numpy()
    best = json.loads((config.RESULTS / "best_params.json").read_text())
    cv = pd.read_csv(config.RESULTS / "tuning_cv.csv").groupby("model")[RANK_BY].max().to_dict()
    rows, tuned_scores, scores_all = [], {}, {}
    for name in MODEL_ORDER:
        for setting, params in (("default", DEFAULTS[name]), ("tuned", best[name])):
            found, scores, scorer = evaluate_candidate(name, setting, params, train, valid)
            rows += found
            print(name, setting, round(found[1]["roc_auc"], 4), round(found[1]["average_precision"], 4), found[1]["total_cost"], flush=True)
            if setting == "tuned":
                tuned_scores[name], scores_all[name] = scores, scorer(X_all)
    X, y = features_and_target(train)
    decisions = {}
    for name, dummy in dummy_policies().items():
        decisions[name] = dummy.fit(X, y).predict(valid[config.TARGET].to_frame())
        metrics = all_metrics(yv, decisions[name])
        rows.append({"model": name, "setting": "baseline", "threshold_rule": "none", **metrics, "params": "{}"})
        log_run("EXP-3-validation-v2", name, evaluated_on="validation", metrics=metrics, features="none",
                cost_per_1000=metrics["cost_per_1000"], interpretation="Baseline policy")
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS / "validation_comparison.csv", index=False)
    pd.DataFrame({"row_id": everyone["row_id"], "actual": everyone[config.TARGET], **scores_all,
                  "primary": prospective_mask(everyone, config.TRAIN_END)}).to_csv(PREDICTIONS, index=False)

    final = table[(table.setting == "tuned") & (table.threshold_rule == "cost-optimal")].set_index("model")
    selected, never = choose_model(final["total_cost"].to_dict(), cv), "Dummy: never flag"
    decisions = {never: decisions[never], **{n: (s >= final.loc[n, "threshold"]).astype(int) for n, s in tuned_scores.items()}}
    day_bootstrap(valid, decisions, never).to_csv(config.RESULTS / "validation_cost_intervals.csv", index=False)
    day_bootstrap(valid, decisions, selected).to_csv(config.RESULTS / "validation_cost_vs_selected.csv", index=False)
    cohort_results(train, everyone, scores_all, final["threshold"].to_dict()).to_csv(config.RESULTS / "validation_cohorts.csv", index=False)
    choice = {"selected_model": selected, "beats_never_flag": bool(final.loc[selected, "total_cost"] < yv.sum()),
              "lowest_cost_model": final["total_cost"].idxmin(), "tolerance": COST_TOLERANCE, "threshold": final.loc[selected, "threshold"],
              "params": best[selected], "validation_cost": {n: int(c) for n, c in final["total_cost"].items()}, "never_flag_cost": int(yv.sum()),
              "cv_average_precision": {n: cv[n] for n in final.index},
              "within_tolerance": [n for n, c in final["total_cost"].items() if c <= final["total_cost"].min() * (1 + COST_TOLERANCE)]}
    (config.RESULTS / "selection.json").write_text(json.dumps(choice, indent=2) + "\n")
    log_run("SELECTION-v2", selected, evaluated_on="validation", hyperparameters=best[selected],
            cost_per_1000=final.loc[selected, "cost_per_1000"], interpretation=json.dumps(choice["within_tolerance"]))
    print(json.dumps(choice, indent=2))


if __name__ == "__main__":
    main()
