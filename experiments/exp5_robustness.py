"""Experiment 5: robustness on COPIES of the validation data. Thresholds stay frozen."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import best_params, chosen_threshold, fast_scorer, load_candidate, load_xy, save_table, selection
from src import config
from src.metrics import all_metrics, best_threshold
from src.model_specs import DT, LR, NEEDS_SCALING, RF, make_model
from src.plotting import MODEL_COLORS, MUTED, save
from src.preprocessing import build_pipeline
from src.tracking import log_run

SEEDS = range(config.SEED, config.SEED + 5)
CONTINUOUS = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights"]


def with_missing(X, share, rng, columns=None):
    """Blank random cells. The pipeline fills them with training medians or most frequent values."""
    out = X.copy()
    for column in columns or config.FEATURES:
        blank = rng.random(len(out)) < share
        out[column] = out[column].astype(object).where(~blank, np.nan) if out[column].dtype.kind not in "fi" \
            else out[column].astype(float).mask(blank)
    return out


def with_noise(X, level, rng, spread):
    """Add Gaussian noise of `level` training standard deviations, kept as whole non-negative numbers."""
    out = X.copy()
    for column in CONTINUOUS:
        out[column] = (out[column] + rng.normal(0, level * spread[column], len(out))).round().clip(lower=0)
    return out


def with_new_category(X, share, rng):
    out = X.copy()
    out["market_segment"] = out["market_segment"].astype(object).where(rng.random(len(out)) >= share, "Unseen segment")
    return out


def scenarios(spread):
    """name, kind, level, function(copy of X, random generator)"""
    yield "No change", "reference", 0.0, lambda X, r: X.copy()
    for share in (.05, .10, .20, .40):
        yield "Missing cells in every input", "artificial stress", share, lambda X, r, s=share: with_missing(X, s, r)
    for column in ("lead_time", "market_segment", "hotel"):
        yield f"{column} always missing", "realistic", 1.0, lambda X, r, c=column: with_missing(X, 1.01, r, [c])
    for level in (.1, .25, .5, 1.0):
        yield "Noise in lead time and stay", "realistic" if level < .2 else "artificial stress", level, \
            lambda X, r, v=level: with_noise(X, v, r, spread)
    for share in (.1, .5, 1.0):
        yield "Unseen market segment", "realistic" if share < .2 else "artificial stress", share, \
            lambda X, r, s=share: with_new_category(X, s, r)


def perturbation_tests(models, Xv, yv, spread):
    rows = []
    for scenario, kind, level, change in scenarios(spread):
        for name, score in models.items():
            repeats = []
            for seed in SEEDS if 0 < level < 1 or "Noise" in scenario else [config.SEED]:
                scores = score(change(Xv, np.random.default_rng(seed)))
                repeats.append(all_metrics(yv, scores >= chosen_threshold(name), scores))
            table = pd.DataFrame(repeats)
            rows.append({"scenario": scenario, "kind": kind, "level": level, "model": name, "repeats": len(table),
                         **table[["roc_auc", "precision", "recall", "cost_per_1000"]].mean().to_dict(),
                         "cost_per_1000_std": table["cost_per_1000"].std() if len(table) > 1 else 0.0})
            log_run("EXP-5-robustness", name, evaluated_on="validation copy", hyperparameters={"scenario": scenario, "level": level},
                    metrics=rows[-1], cost_per_1000=rows[-1]["cost_per_1000"], interpretation=kind)
        print(scenario, level, flush=True)
    return save_table(rows, "exp5_perturbations")


def hotel_shift(name, X, y, Xv, yv):
    """Train on one hotel, use on the other. Thresholds come from the hotel the model knows."""
    rows = []
    for source in ("City Hotel", "Resort Hotel"):
        known = (X["hotel"] == source).to_numpy()
        pipe = build_pipeline(make_model(name, **best_params()[name]), NEEDS_SCALING[name]).fit(X[known], y[known])
        home = (Xv["hotel"] == source).to_numpy()
        score = fast_scorer(pipe)
        home_scores = score(Xv[home])
        threshold = best_threshold(yv[home], home_scores)["threshold"]
        for target, mask in ((source, home), ({"City Hotel": "Resort Hotel", "Resort Hotel": "City Hotel"}[source], ~home)):
            scores = score(Xv[mask])
            metrics = all_metrics(yv[mask], scores >= threshold, scores)
            rows.append({"trained_on": source, "used_on": target, "bookings": int(mask.sum()), **metrics,
                         "never_flag_cost_per_1000": 1000 * yv[mask].mean()})
            log_run("EXP-5-hotel-shift", name, evaluated_on=f"validation: {target}", metrics=metrics,
                    hyperparameters={"trained_on": source}, cost_per_1000=metrics["cost_per_1000"])
    return save_table(rows, "exp5_hotel_shift")


def hotel_mix(name, score, Xv, yv):
    """Change only the share of City Hotel bookings by resampling validation copies."""
    city, resort = np.flatnonzero(Xv["hotel"] == "City Hotel"), np.flatnonzero(Xv["hotel"] == "Resort Hotel")
    scores, threshold, rows = score(Xv), chosen_threshold(name), []
    for share in (0, .25, .5, .75, 1):
        costs = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            pick = np.concatenate([rng.choice(city, int(10_000 * share)), rng.choice(resort, 10_000 - int(10_000 * share))])
            m = all_metrics(yv[pick], scores[pick] >= threshold)
            costs.append((m["cost_per_1000"], 1000 * yv[pick].mean()))
        rows.append({"city_share": share, "cost_per_1000": np.mean(costs, axis=0)[0], "never_flag_cost_per_1000": np.mean(costs, axis=0)[1]})
    return save_table(rows, "exp5_hotel_mix")


def main():
    X, y, Xv, yv = load_xy()
    before = Xv.copy()
    selected = selection()["selected_model"]
    names = list(dict.fromkeys([selected, LR, DT, RF]))[:4]
    models = {n: fast_scorer(load_candidate(n)) for n in names}
    table = perturbation_tests(models, Xv, yv, X[CONTINUOUS].std())
    print(table[table.model == selected].round(3).to_string())
    print(hotel_shift(selected, X, y, Xv, yv).round(3).to_string())
    print(hotel_mix(selected, models[selected], Xv, yv).round(1).to_string())
    pd.testing.assert_frame_equal(before, Xv)          # the evaluation data itself was never modified

    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
    base = table[table.scenario == "No change"].set_index("model")["roc_auc"]
    for ax, (scenario, label) in zip(axes, [("Missing cells in every input", "Share of blank cells"),
                                            ("Noise in lead time and stay", "Noise (training std. dev.)"),
                                            ("Unseen market segment", "Share with an unseen segment")]):
        for name in names:
            part = table[(table.scenario == scenario) & (table.model == name)]
            ax.plot([0, *part["level"]], [base[name], *part["roc_auc"]], marker="o", markersize=5,
                    color=MODEL_COLORS[name], label=name)
        ax.axhline(.5, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.3)
        ax.set(title=scenario, xlabel=label)
    axes[0].set_ylabel("ROC-AUC (dashed: random)"); axes[0].set_ylim(.48, .74); axes[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, .1))
    save(fig, "exp5_robustness")


if __name__ == "__main__":
    main()
