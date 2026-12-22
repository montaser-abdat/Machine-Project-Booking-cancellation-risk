"""Experiment 4: decision threshold, ranking curves and score groups, all on validation."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from experiments.common import chosen_threshold, save_table, selection
from src import config
from src.metrics import all_metrics, best_threshold, threshold_table
from src.model_specs import LR, DT, RF, KNN, SVM, REFERENCE_THRESHOLD
from src.plotting import CANCELLED, INK, KEPT, MODEL_COLORS, MUTED, save
from src.score_groups import build_score_groups
from src.select_model import PREDICTIONS
from src.splitting import development_split, prospective_mask
from src.tracking import log_run

THEORETICAL = config.COST_FALSE_POSITIVE / (config.COST_FALSE_POSITIVE + config.COST_FALSE_NEGATIVE)


def compare_thresholds(name, y, scores) -> pd.DataFrame:
    options = {"Reference threshold": REFERENCE_THRESHOLD[name], "Cost-optimal threshold": chosen_threshold(name)}
    if name != SVM:
        options["2/3 (only right if calibrated)"] = THEORETICAL
    rows = [{"policy": f"{name}: {k}", "threshold": t, **all_metrics(y, scores >= t, scores)} for k, t in options.items()]
    rows += [{"policy": "Dummy: never flag", "threshold": np.inf, **all_metrics(y, np.zeros(len(y), int))},
             {"policy": "Dummy: always flag", "threshold": -np.inf, **all_metrics(y, np.ones(len(y), int))}]
    for row in rows:
        log_run("EXP-4-threshold", row["policy"], evaluated_on="validation", metrics={k: v for k, v in row.items() if k != "policy"},
                cost_per_1000=row["cost_per_1000"])
    return save_table(rows, "exp4_thresholds")


def threshold_stability(y, scores, days, repeats=300) -> dict:
    """Choose the threshold on resampled days, then measure it on the days left out."""
    rng, unique = np.random.default_rng(config.SEED), np.unique(days)
    rows_of_day = {d: np.flatnonzero(days == d) for d in unique}
    thresholds, inside, outside = [], [], []
    for _ in range(repeats):
        picked = rng.choice(unique, len(unique))
        left_out = np.setdiff1d(unique, picked)
        a, b = (np.concatenate([rows_of_day[d] for d in group]) for group in (picked, left_out))
        best = best_threshold(y[a], scores[a])
        thresholds.append(best["threshold"])
        inside.append(1000 * best["total_cost"] / len(a))
        outside.append(all_metrics(y[b], scores[b] >= best["threshold"])["cost_per_1000"])
    return {"threshold_low": np.quantile(thresholds, .025), "threshold_median": np.median(thresholds),
            "threshold_high": np.quantile(thresholds, .975), "cost_per_1000_on_chosen_days": np.mean(inside),
            "cost_per_1000_on_left_out_days": np.mean(outside), "optimism_per_1000": np.mean(outside) - np.mean(inside)}


def prospective_ranking(y, predictions, valid) -> pd.DataFrame:
    """ROC-AUC for all validation bookings and for those created after the training period."""
    recent = prospective_mask(valid, config.TRAIN_END).to_numpy()
    return pd.DataFrame([{"model": m, "roc_auc_all": roc_auc_score(y, predictions[m]), "bookings_prospective": int(recent.sum()),
                          "roc_auc_prospective": roc_auc_score(y[recent], predictions[m][recent])} for m in (LR, DT, RF, KNN, SVM)])


def plot_threshold(name, y, scores):
    table = threshold_table(y, scores).replace(np.inf, np.nan).dropna(subset=["threshold"])
    chosen, reference = chosen_threshold(name), REFERENCE_THRESHOLD[name]
    never = 1000 * y.mean()
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 3.1))
    left.plot(table["threshold"], table["cost_per_1000"], color=KEPT)
    left.axhline(never, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.3)
    left.text(table["threshold"].max(), never + 12, f"Never flag: {never:.0f}", fontsize=8.5, color=INK, ha="right")
    for t, label, offset, side in ((reference, "Reference", (10, 8), "left"), (chosen, "Chosen", (0, -36), "center")):
        cost = all_metrics(y, scores >= t)["cost_per_1000"]
        left.plot(t, cost, "o", color=CANCELLED, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        left.annotate(f"{label} {t:.2f}\ncost {cost:.0f}", (t, cost), xytext=offset, textcoords="offset points",
                      ha=side, fontsize=8.5)
    left.set(title="Decision cost at every threshold", xlabel="Threshold on the model score", ylabel="Cost per 1,000 bookings",
             ylim=(table["cost_per_1000"].min() * .35, never * 2))
    right.plot(table["threshold"], table["precision"], color=KEPT, label="Precision")
    right.plot(table["threshold"], table["recall"], color=CANCELLED, label="Recall")
    right.axvline(chosen, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.3)
    right.set(title="Precision and recall trade-off", xlabel="Threshold on the model score", ylim=(0, 1.02))
    right.legend(loc="center right")
    save(fig, "exp4_threshold")


def plot_confusions(table):
    picks = table[~table["policy"].str.contains("always|2/3")]
    fig, axes = plt.subplots(1, len(picks), figsize=(8.8, 2.7))
    for ax, row in zip(axes, picks.itertuples()):
        cells = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ax.imshow(cells, cmap="Blues", vmin=0, vmax=picks[["tn", "fp", "fn", "tp"]].to_numpy().max() * 1.3)
        for (i, j), value in np.ndenumerate(cells):
            ax.text(j, i, f"{'TN FP FN TP'.split()[2 * i + j]}\n{value:,}", ha="center", va="center", fontsize=9,
                    color="white" if value > 13000 else INK)
        ax.set_xticks([0, 1], ["Not flagged", "Flagged"]); ax.set_yticks([0, 1], ["Kept", "Cancelled"])
        ax.set_title(row.policy.replace(": ", ":\n", 1) + f"\ncost {row.total_cost:,}", fontsize=9); ax.grid(False)
    save(fig, "exp4_confusion")


def plot_ranking(y, predictions):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 3.7))
    for name in (LR, DT, RF, KNN, SVM):
        scores = predictions[name].to_numpy()
        metrics = all_metrics(y, scores >= 0, scores)
        fpr, tpr, _ = roc_curve(y, scores)
        precision, recall, _ = precision_recall_curve(y, scores)
        left.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=1.7, label=f"{name} ({metrics['roc_auc']:.3f})")
        right.step(recall, precision, color=MODEL_COLORS[name], linewidth=1.7, where="post", label=f"{name} ({metrics['average_precision']:.3f})")
    left.plot([0, 1], [0, 1], color=MUTED, linestyle=(0, (6, 4)), linewidth=1.2)
    right.axhline(y.mean(), color=MUTED, linestyle=(0, (6, 4)), linewidth=1.2)
    left.set(title="ROC curve (area in brackets)", xlabel="False-positive rate", ylabel="Recall")
    right.set(title="Precision-recall curve (average precision)", xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
    left.legend(fontsize=8, loc="lower right"); right.legend(fontsize=8, loc="lower left")
    save(fig, "exp4_ranking")


def plot_groups(groups, base_rate):
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    x = np.arange(len(groups))
    bars = ax.bar(x, groups["observed_rate"], width=.6, color=KEPT)
    for bar, rate in zip(bars, groups["observed_rate"]):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + .015, f"{rate:.0%}", ha="center", fontsize=8.5)
    ax.axhline(base_rate, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.3)
    ax.set_xticks(x, [f"{r.score_low:.2f} to\n{r.score_high:.2f}" for r in groups.itertuples()], fontsize=8)
    ax.set(title="Observed cancellation rate by score group (dashed: overall)", xlabel="Model score range", ylim=(0, 1.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(axis="x", visible=False)
    save(fig, "exp4_score_groups")


def main():
    name = selection()["selected_model"]
    predictions = pd.read_csv(PREDICTIONS)
    y, scores = predictions["actual"].to_numpy(), predictions[name].to_numpy()
    table = compare_thresholds(name, y, scores)
    print(table[["policy", "threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn", "total_cost"]].round(3).to_string())
    valid = development_split()[1]
    print(save_table(prospective_ranking(y, predictions, valid), "exp4_prospective_ranking").round(3).to_string())
    days = valid["arrival_date"].to_numpy()
    print(save_table([threshold_stability(y, scores, days)], "exp4_threshold_stability").T)
    groups = pd.DataFrame(build_score_groups(y, scores))
    groups.to_csv(config.RESULTS / "score_groups.csv", index=False)
    print(groups.round(3).to_string())
    plot_threshold(name, y, scores); plot_confusions(table); plot_ranking(y, predictions); plot_groups(groups, y.mean())


if __name__ == "__main__":
    main()
