"""Permanent experiment log. Rows are only appended, failures included."""
import csv
import json
import subprocess
from datetime import datetime, timezone

from src import config

COLUMNS = ["experiment_id", "executed_at_utc", "dataset_sha256", "split_id", "evaluated_on", "model",
           "hyperparameters", "features", "preprocessing", "seed", "metrics", "runtime_seconds",
           "cost_per_1000", "status", "error", "interpretation", "git_commit"]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "not available"


def log_run(experiment_id: str, model: str, *, evaluated_on: str, hyperparameters=None, metrics=None,
            features="16 approved features", preprocessing="", runtime=None, cost_per_1000=None,
            status="completed", error="", interpretation=""):
    """status: completed | unsuccessful (valid but poor result) | failed (technical error) | aborted."""
    row = dict(
        experiment_id=experiment_id, executed_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        dataset_sha256=config.RAW_SHA256[:12], split_id="arrival-date-v1", evaluated_on=evaluated_on, model=model,
        hyperparameters=json.dumps(hyperparameters or {}, default=str), features=features,
        preprocessing=preprocessing, seed=config.SEED,
        metrics=json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in (metrics or {}).items()}),
        runtime_seconds="" if runtime is None else round(runtime, 2),
        cost_per_1000="" if cost_per_1000 is None else round(cost_per_1000, 2),
        status=status, error=error, interpretation=interpretation, git_commit=git_commit())
    is_new = not config.EXPERIMENT_LOG.exists()
    with open(config.EXPERIMENT_LOG, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
