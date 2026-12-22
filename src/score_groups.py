"""Ten score groups with the cancellation rate that was actually observed on validation bookings."""
import numpy as np

MIN_GROUP_SIZE = 100       # below this the observed rate is shown as uncertain


def build_score_groups(y, scores, groups: int = 10) -> list[dict]:
    """Equal-frequency groups. Bookings with the same score always stay together, so a model with
    many repeated scores can produce fewer than ten groups of unequal size."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    inner_edges = np.unique(np.quantile(scores, np.arange(1, groups) / groups, method="lower"))
    member = np.searchsorted(inner_edges, scores, side="left")
    rows = []
    for number, value in enumerate(np.unique(member), 1):
        inside = member == value
        rows.append({"group": number, "score_low": float(scores[inside].min()), "score_high": float(scores[inside].max()),
                     "mean_score": float(scores[inside].mean()), "bookings": int(inside.sum()),
                     "cancellations": int(y[inside].sum()), "observed_rate": float(y[inside].mean()),
                     "enough_data": bool(inside.sum() >= MIN_GROUP_SIZE)})
    return rows


def find_score_group(groups: list[dict], score: float) -> dict | None:
    """The group whose range is closest to the score, or None outside the validated range."""
    if not groups[0]["score_low"] <= score <= groups[-1]["score_high"]:
        return None
    return min(groups, key=lambda g: max(g["score_low"] - score, score - g["score_high"], 0))
