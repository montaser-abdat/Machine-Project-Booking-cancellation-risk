"""One implementation of every metric, used by experiments, tests, report and app."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE


def confusion_counts(y_true, y_pred) -> dict:
    """Counts for class 1 = cancelled."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
    }


def decision_cost(fp: int, fn: int) -> int:
    return COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp


def _ratio(top, bottom) -> float:
    return float(top / bottom) if bottom else 0.0


def all_metrics(y_true, y_pred, scores=None) -> dict:
    """Threshold metrics from y_pred, ranking metrics from the continuous scores.

    average_precision is scikit-learn's step-wise area under the precision-recall curve.
    Without scores the ranking metrics are None (shown as "not available").
    """
    c = confusion_counts(y_true, y_pred)
    n = sum(c.values())
    precision, recall = _ratio(c["tp"], c["tp"] + c["fp"]), _ratio(c["tp"], c["tp"] + c["fn"])
    cost = decision_cost(c["fp"], c["fn"])
    return {
        "accuracy": (c["tp"] + c["tn"]) / n, "precision": precision, "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "roc_auc": None if scores is None else float(roc_auc_score(y_true, scores)),
        "average_precision": None if scores is None else float(average_precision_score(y_true, scores)),
        **c, "total_cost": cost, "cost_per_booking": cost / n, "cost_per_1000": 1000 * cost / n,
    }


def threshold_table(y_true, scores) -> pd.DataFrame:
    """Confusion counts and cost for every distinct score used as 'flag if score >= threshold'."""
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], y_true[order]
    last_of_tie = np.append(s[1:] != s[:-1], True)     # tied scores must be flagged together
    tp, fp = np.cumsum(y)[last_of_tie], np.cumsum(1 - y)[last_of_tie]
    positives, negatives = int(y.sum()), int((1 - y).sum())
    table = pd.DataFrame({"threshold": s[last_of_tie], "tp": tp, "fp": fp,
                          "fn": positives - tp, "tn": negatives - fp})
    never_flag = pd.DataFrame([{"threshold": np.inf, "tp": 0, "fp": 0, "fn": positives, "tn": negatives}])
    table = pd.concat([never_flag, table], ignore_index=True)
    table["total_cost"] = decision_cost(table["fp"], table["fn"])
    table["cost_per_1000"] = 1000 * table["total_cost"] / len(y)
    table["precision"] = np.where(table.tp + table.fp > 0, table.tp / (table.tp + table.fp).clip(lower=1), np.nan)
    table["recall"] = table.tp / max(positives, 1)
    return table


def best_threshold(y_true, scores) -> dict:
    """Cheapest threshold. A cost tie goes to the higher threshold, which flags fewer guests.

    The value is placed halfway to the next lower score. Decisions on these scores are unchanged, and
    tiny floating-point differences between computers cannot flip a block of identical bookings."""
    table = threshold_table(y_true, scores)
    position = int(table["total_cost"].to_numpy().argmin())      # rows run from high to low threshold
    threshold = float(table["threshold"].iloc[position])
    if np.isfinite(threshold) and position + 1 < len(table):
        threshold = (threshold + float(table["threshold"].iloc[position + 1])) / 2
    return {"threshold": threshold, "total_cost": int(table["total_cost"].iloc[position])}
