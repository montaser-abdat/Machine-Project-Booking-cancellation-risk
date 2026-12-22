"""The single evaluation on 2017 arrivals. Run once, after everything is frozen.

    python -m src.final_evaluation --confirm-one-time-evaluation

The lock file is written BEFORE any 2017 row is read. While it exists the command refuses to run.
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_cleaning import clean_bookings, features_and_target
from src.data_loading import file_sha256, load_sealed_test
from src.freeze import CONFIG_FILE, MODEL_FILE
from src.metrics import all_metrics
from src.model_specs import dummy_policies
from src.preprocessing import risk_scores
from src.score_groups import find_score_group
from src.select_model import day_bootstrap
from src.splitting import development_split, prospective_mask
from src.tracking import git_commit, log_run

LOCK = config.FINAL_TEST_DIR / "EVALUATION_LOCK.json"
NEVER = "Dummy: never flag"


class AlreadyEvaluated(RuntimeError):
    pass


def create_lock(path, details: dict):
    """Mode 'x' fails if the file exists, so two runs can never both succeed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as handle:
            json.dump({"status": "started", "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "git_commit": git_commit(), **details}, handle, indent=2)
    except FileExistsError:
        raise AlreadyEvaluated(f"{path.name} exists: the final evaluation has already been used.") from None


def check_fingerprint(path, expected: str):
    if file_sha256(path) != expected:
        raise ValueError(f"{path.name} does not match the frozen fingerprint.")


def verify_frozen_model():
    frozen = json.loads(CONFIG_FILE.read_text())
    check_fingerprint(MODEL_FILE, frozen["model_sha256"])
    check_fingerprint(config.SPLIT_MANIFEST, frozen["split_manifest_sha256"])
    if frozen["features"] != config.FEATURES:
        raise ValueError("The feature list changed after freezing.")
    return frozen, joblib.load(MODEL_FILE)


def evaluate(frozen, model, raw: pd.DataFrame) -> dict:
    """Score cleaned rows with the frozen model and the predeclared baselines."""
    data = clean_bookings(raw).reset_index(drop=True)
    X, y = features_and_target(data)
    scores = risk_scores(model, X)
    flagged = (scores >= frozen["threshold"]).astype(int)
    train, _ = development_split()
    decisions = {frozen["model"]: flagged}
    for name, dummy in dummy_policies().items():
        decisions[name] = dummy.fit(train[config.FEATURES[:1]], train[config.TARGET]).predict(data[["row_id"]])
    # Primary cohort: bookings created after 31 December 2016, when model AND threshold already existed.
    primary = prospective_mask(data, config.VALIDATION_END).to_numpy()
    results = [{"policy": n, **all_metrics(y[primary], d[primary], scores[primary] if n == frozen["model"] else None)} for n, d in decisions.items()]
    subsets = {"All 2017 arrivals": np.ones(len(data), bool), "Created after 30 June 2016": prospective_mask(data, config.TRAIN_END).to_numpy(),
               "Primary, City Hotel": primary & (data["hotel"] == "City Hotel").to_numpy(),
               "Primary, Resort Hotel": primary & (data["hotel"] == "Resort Hotel").to_numpy()}
    by_subset = [{"subset": s, "policy": n, "bookings": int(m.sum()), "cancellation_rate": y[m].mean(),
                  **all_metrics(y[m], decisions[n][m], scores[m] if n == frozen["model"] else None)}
                 for s, m in subsets.items() for n in (frozen["model"], NEVER)]
    member = [g["group"] if (g := find_score_group(frozen["score_groups"], s)) else 0 for s in scores]
    observed = pd.DataFrame({"group": member, "y": y})[primary].groupby("group")["y"].agg(["size", "mean"]).reset_index()
    validation_rate = {g["group"]: g["observed_rate"] for g in frozen["score_groups"]}
    observed["validation_rate"] = observed["group"].map(validation_rate)
    return {"results": pd.DataFrame(results), "subsets": pd.DataFrame(by_subset),
            "intervals": day_bootstrap(data[primary].reset_index(drop=True), {n: d[primary] for n, d in decisions.items()}, NEVER),
            "score_groups": observed.rename(columns={"size": "bookings", "mean": "observed_rate"}),
            "predictions": pd.DataFrame({"row_id": data["row_id"], "actual": y, "score": scores, "flagged": flagged, "primary": primary}),
            "raw_rows": len(raw), "rows": len(data), "primary_rows": int(primary.sum()), "cancellation_rate": float(np.mean(y[primary]))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--confirm-one-time-evaluation", action="store_true")
    if not parser.parse_args(argv).confirm_one_time_evaluation:
        sys.exit("Nothing was evaluated. Add --confirm-one-time-evaluation to use the single final evaluation.")
    frozen, model = verify_frozen_model()
    create_lock(LOCK, {"model_sha256": frozen["model_sha256"], "threshold": frozen.get("threshold")})
    out = evaluate(frozen, model, load_sealed_test())
    for key in ("results", "subsets", "intervals", "score_groups"):
        out[key].to_csv(config.FINAL_TEST_DIR / f"{key}.csv", index=False)
    out["predictions"].to_csv(config.FINAL_TEST_DIR / "predictions.csv.gz", index=False)
    lock = json.loads(LOCK.read_text())
    lock |= {"status": "completed", "raw_rows": out["raw_rows"], "rows_after_cleaning": out["rows"], "primary_rows": out["primary_rows"],
             "cancellation_rate": out["cancellation_rate"],
             "disclosure": "An earlier version of this project already evaluated on 2017 arrivals. This is a re-isolated holdout."}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    for row in out["results"].to_dict("records"):
        log_run("FINAL-TEST", row["policy"], evaluated_on="final test 2017", metrics=row, cost_per_1000=row["cost_per_1000"],
                hyperparameters={"threshold": frozen["threshold"]} if row["policy"] == frozen["model"] else {},
                interpretation="Single controlled evaluation of the frozen model")
    print(out["results"].round(4).to_string(), "\n", out["subsets"].round(4).to_string(), "\n", out["intervals"].round(2).to_string())


if __name__ == "__main__":
    main()
