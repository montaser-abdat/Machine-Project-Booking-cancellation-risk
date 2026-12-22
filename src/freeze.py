"""Freeze the selected model, threshold and score groups before the final evaluation."""
import json
import platform
import shutil
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import pandas as pd

from src import config
from src.data_cleaning import features_and_target
from src.data_loading import file_sha256
from src.model_specs import NEEDS_SCALING
from src.models.knn_scratch import KNNScratch
from src.preprocessing import build_preprocessor
from src.select_model import CANDIDATES
from src.splitting import development_split, prospective_split
from src.tracking import git_commit

MODEL_FILE = config.ARTIFACTS / "model.joblib"
CONFIG_FILE = config.ARTIFACTS / "frozen_config.json"
REFERENCE_FILE = config.ARTIFACTS / "training_reference.joblib"
FINAL_LOCK = config.FINAL_TEST_DIR / "EVALUATION_LOCK.json"


def build_training_reference():
    """Distinct training bookings for the 'similar bookings' table.

    Identical bookings are merged into one profile with counts. Otherwise five rooms of the same
    group reservation would fill the whole table."""
    X, y = features_and_target(development_split()[0])
    profiles = X.assign(target=y).groupby(config.FEATURES, dropna=False)["target"].agg(["size", "sum"]).reset_index()
    profiles = profiles.rename(columns={"size": "bookings", "sum": "cancelled"})
    prep = build_preprocessor(scale=True).fit(X)
    majority = (profiles["cancelled"] * 2 > profiles["bookings"]).astype(int)
    knn = KNNScratch(k=5).fit(prep.transform(profiles[config.FEATURES]), majority)
    joblib.dump({"preprocessor": prep, "knn": knn, "profiles": profiles}, REFERENCE_FILE, compress=3)


def input_limits(X: pd.DataFrame) -> dict:
    return {c: [float(X[c].min()), float(X[c].max())] for c in config.NUMERIC_FEATURES}


def input_defaults(X: pd.DataFrame) -> dict:
    """Training medians and most frequent categories."""
    numbers = {c: int(X[c].median()) for c in config.NUMERIC_FEATURES + config.BINARY_FEATURES}
    return numbers | {c: X[c].mode()[0] for c in config.CATEGORICAL_FEATURES}


def main():
    if FINAL_LOCK.exists():
        raise SystemExit("The final evaluation already ran. The frozen model must not change any more.")
    choice = json.loads((config.RESULTS / "selection.json").read_text())
    name = choice["selected_model"]
    shutil.copyfile(CANDIDATES / f"{name.split()[0].lower()}.joblib", MODEL_FILE)
    build_training_reference()
    X, _ = features_and_target(development_split()[0])
    groups = pd.read_csv(config.RESULTS / "score_groups.csv").to_dict("records")
    frozen = {
        "version": "2.0.0", "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit_before_freeze": git_commit(), "model": name, "params": choice["params"],
        "threshold": choice["threshold"], "threshold_rule": "minimum validation cost, ties to the higher threshold",
        "decision_rule": "flag for review if score >= threshold",
        "features": config.FEATURES,
        "preprocessing": "median imputation" + (" + StandardScaler" if NEEDS_SCALING[name] else " (no scaling)")
                         + "; most-frequent imputation + one-hot encoding (min_frequency=30)",
        "training_policy": "fitted on arrivals 2015-07-01 to 2016-06-30 only, no refit",
        "validation_cohort": "arrivals 2016-07-01 to 2016-12-31 created after 2016-06-30",
        "seed": config.SEED, "costs": {"false_positive": config.COST_FALSE_POSITIVE, "false_negative": config.COST_FALSE_NEGATIVE},
        "metric_definitions": "src/metrics.py; positive class 1 = cancelled; average precision = step-wise PR area",
        "score_groups": groups, "defaults": input_defaults(X), "training_limits": input_limits(X),
        "longest_validated_lead_time": int(prospective_split()[1]["lead_time"].max()),
        "categories": {c: sorted(X[c].dropna().unique()) for c in config.CATEGORICAL_FEATURES},
        "model_sha256": file_sha256(MODEL_FILE), "dataset_sha256": config.RAW_SHA256,
        "split_manifest_sha256": file_sha256(config.SPLIT_MANIFEST),
        "environment": {"python": platform.python_version(), "platform": platform.system(),
                        **{p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "joblib")}},
    }
    CONFIG_FILE.write_text(json.dumps(frozen, indent=2) + "\n")
    print("Frozen:", name, "threshold", round(choice["threshold"], 4), "model", frozen["model_sha256"][:12])


if __name__ == "__main__":
    main()
