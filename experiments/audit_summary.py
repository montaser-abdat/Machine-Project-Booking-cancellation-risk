"""Collect the audit evidence: before/after on identical bookings, and one row per diagnostic question."""
import json

import numpy as np
import pandas as pd

from src import config
from src.metrics import all_metrics
from src.select_model import cohort_masks
from src.splitting import development_split

OUT = config.ROOT / "reports" / "audit"


def before_after() -> pd.DataFrame:
    """Original and corrected models scored on the SAME bookings, each at its own frozen threshold."""
    train, valid = development_split()
    old_scores = pd.read_csv(OUT / "original_results" / "validation_predictions.csv.gz").set_index("row_id").loc[valid["row_id"]]
    new_scores = pd.read_csv(config.RESULTS / "validation_predictions.csv.gz").set_index("row_id").loc[valid["row_id"]]
    old_table, new_table = (pd.read_csv(p / "validation_comparison.csv").query("setting == 'tuned' and threshold_rule == 'cost-optimal'").set_index("model")
                            for p in (OUT / "original_results", config.RESULTS))
    old_choice, new_choice = (json.loads((p / "selection.json").read_text())["selected_model"] for p in (OUT / "original_results", config.RESULTS))
    y, masks, rows = valid[config.TARGET].to_numpy(), cohort_masks(train, valid), []
    wanted = ["All validation arrivals", "Created after the cutoff (primary)", "Primary, new pattern", "Primary, identical rows counted once"]
    for version, scores, table, choice, features in (("Original", old_scores, old_table, old_choice, "16 features with customer_type"),
                                                     ("Corrected", new_scores, new_table, new_choice, "15 features, customer_type removed")):
        for model in table.index:
            for cohort in wanted:
                m, s = masks[cohort], scores[model].to_numpy()
                r = all_metrics(y[m], s[m] >= table.loc[model, "threshold"], s[m])
                rows.append({"version": version, "model": model, "selected": model == choice, "features": features, "preprocessing": "fitted on training rows only (unchanged)",
                             "threshold_chosen_on": "all validation arrivals" if version == "Original" else "bookings created after the cutoff", "cohort": cohort, "bookings": int(m.sum()),
                             **{k: r[k] for k in ("precision", "recall", "f1", "roc_auc", "average_precision", "tp", "fp", "fn", "tn", "cost_per_1000")},
                             "never_flag_cost_per_1000": 1000 * y[m].mean(), "saving": 1 - r["total_cost"] / y[m].sum()})
    return pd.DataFrame(rows)


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def diagnostics() -> pd.DataFrame:
    """Every text below is filled with numbers from the saved diagnostic files."""
    cohorts, dup, horizon = read("original_cohorts").set_index("cohort"), read("duplicate_policies").set_index(["model", "training_policy"]), read("cutoff_horizons")
    ablation, agent, ratio = read("feature_ablation").set_index(["features", "model"]), read("agent_folds"), read("cost_ratio_sensitivity").set_index(["cost_fp", "cost_fn", "model"])
    transfer, moved, late = read("threshold_transfer").set_index("model"), read("distribution_shift").set_index("feature"), read("value_by_cancellation_time").set_index("value")
    facts, stable = json.loads((OUT / "original_facts.json").read_text()), pd.read_csv(config.RESULTS / "exp4_threshold_stability.csv").iloc[0]
    now = pd.read_csv(config.RESULTS / "validation_cohorts.csv").set_index(["cohort", "model"])
    tuning = pd.read_csv(config.RESULTS / "tuning_cv.csv").query("model == 'Random Forest'")
    hotels = pd.read_csv(config.RESULTS / "exp5_hotel_shift.csv").set_index(["trained_on", "used_on"])
    RF, dead = "Random Forest", cohorts.loc["Already cancelled before the model existed"]
    new, later = horizon[(horizon.model == RF) & (horizon.cohort == "Created after the cutoff")], horizon[(horizon.model == RF) & (horizon.cohort == "All later arrivals")]
    codes = agent[agent.model == RF].groupby("input")["average_precision"].mean()
    party = late.loc["customer_type = Transient-Party, blocks of 10+"]
    primary, seen, unseen = (now.loc[(c, RF)] for c in ("Created after the cutoff (primary)", "Primary, pattern seen in training", "Primary, new pattern"))
    columns = ["id", "question", "hypothesis", "changed", "unchanged", "evaluated_on", "result", "interpretation", "conclusion", "remaining_uncertainty"]
    same = "model settings, features, seed"
    rows = [
        ("D1", "Do repeated rows inflate performance?", "Dropping them changes the ranking quality", "training policy for identical rows", same, "bookings created after the cutoff",
         f"RF ROC-AUC keep {dup.loc[(RF, 'Keep all rows'), 'rows_roc_auc']:.3f}, drop {dup.loc[(RF, 'Drop identical rows'), 'rows_roc_auc']:.3f}, weight by block {dup.loc[(RF, 'Weight 1/block size'), 'rows_roc_auc']:.3f}",
         "On later-created bookings the policy has a small effect. Repeats inflated the original saving because whole blocks were already cancelled, not because rows were memorised", "PARTIALLY CONFIRMED", "No booking identifier exists"),
        ("D2", "Does the original validation contain decisions nobody could make?", "Many successes were cancelled before the model existed", "evaluation cohort", "original predictions", "original validation split by outcome date",
         f"{int(dead.tp):,} of {int(cohorts.loc['All validation arrivals (original)'].tp):,} correct flags were already cancelled by 30 June 2016. {facts['shared_cancellation_events']['in_an_event_with_5_or_more_training_rows']} share a cancellation event with training rows",
         "The arrival-based split mixes past decisions into validation", "CONFIRMED", "None for the mechanism"),
        ("D3", "Does the collapse depend on one cutoff?", "The saving disappears at every cutoff", "cutoff date (4 dates)", same, "all later arrivals against later-created bookings",
         f"RF saving {later.saving.min():.1%} to {later.saving.max():.1%} on all later arrivals, {new.saving.min():.1%} to {new.saving.max():.1%} on later-created bookings", "General property of the split, not bad luck", "CONFIRMED", "Later cohorts hold few very long lead times"),
        ("D4", "Is customer_type known at the request?", "Its value changes as arrival approaches", "days between cancellation and arrival", "blocks of 10+ rooms", "development data",
         f"Transient-Party share: kept {party['kept bookings']:.0%}, cancelled 0-7 days before arrival {party['cancelled 0-7 days before']:.0%}, cancelled 121-240 days before {party['cancelled 121-240 days before']:.0%}",
         "A value fixed at the request could not show this pattern", "CONFIRMED", "Strong indirect evidence. The authors do not describe updates of this column"),
        ("D5", "Should the travel-agent code replace the yes/no flag?", "The code improves prediction", "agent representation", same, "eight cutoffs inside the training year", "; ".join(f"{k}: mean AP {v:.3f}" for k, v in codes.items()),
         "Available at the request, but no consistent gain and about 100 more columns", "RULED OUT", "Could help with more history"),
        ("D6", "Is preprocessing leaking or misaligned?", "Statistics or row order are wrong", "independent recomputation", "saved scores", "development data", "All metrics, costs and thresholds match scikit-learn exactly. Automated tests confirm training-only fitting and identical feature order",
         "Implementation is correct", "RULED OUT", "None found"),
        ("D7", "Is the result sensitive to hyperparameters?", "Better settings fix the performance", "32 Random Forest settings", "folds, features, seed", "cross-validation",
         f"CV ROC-AUC {tuning.cv_auc_mean.min():.3f} to {tuning.cv_auc_mean.max():.3f}, average precision {tuning.cv_ap_mean.min():.3f} to {tuning.cv_ap_mean.max():.3f}", "Tuning matters a little and cannot create the missing information", "RULED OUT", "Only course models were tested"),
        ("D8", "Is the threshold stable?", "Another period gives another threshold", "period used to choose it", "Random Forest", "validation", f"Resampled days: {stable.threshold_low:.2f} to {stable.threshold_high:.2f}. A threshold taken from the training year costs {transfer.loc[RF, 'cost_with_earlier_threshold']:,} against {transfer.loc[RF, 'never_flag_cost']:,} for never flagging",
         "The tiny saving does not survive an honest transfer", "CONFIRMED", "Few bookings lie near the threshold"),
        ("D9", "Do later bookings differ?", "Inputs shift over time", "period", "features", "training against later-created bookings", f"Share of bookings that moved to another category: lead time {moved.loc['lead_time'].iloc[0]:.0%}, segment {moved.loc['market_segment'].iloc[0]:.0%}, month {moved.loc['arrival_date_month'].iloc[0]:.0%}",
         "Later-created bookings have shorter lead times and more online bookings", "CONFIRMED", "Partly caused by the six-month window"),
        ("D10", "Does a model transfer between hotels?", "Quality drops at the other hotel", "training hotel", "settings, seed", "validation", f"City model: ROC-AUC {hotels.loc[('City Hotel', 'City Hotel'), 'roc_auc']:.3f} at home, {hotels.loc[('City Hotel', 'Resort Hotel'), 'roc_auc']:.3f} at the resort. Resort model: {hotels.loc[('Resort Hotel', 'Resort Hotel'), 'roc_auc']:.3f} at home, {hotels.loc[('Resort Hotel', 'City Hotel'), 'roc_auc']:.3f} in the city",
         "Moderate loss of ranking quality", "PARTIALLY CONFIRMED", "Only two hotels"),
        ("D11", "Is the cost assumption the reason for the small saving?", "Cheaper flags give clear savings", "cost ratio", "model, scores", "validation, sensitivity only", f"RF saving at FP:FN 2:1 {ratio.loc[(2, 1, RF), 'saving_against_best_dummy']:.1%}, 1:1 {ratio.loc[(1, 1, RF), 'saving_against_best_dummy']:.1%}, 1:2 {ratio.loc[(1, 2, RF), 'saving_against_best_dummy']:.1%}, 1:3 {ratio.loc[(1, 3, RF), 'saving_against_best_dummy']:.1%}",
         "A flag needs 67% certainty under the primary costs, and the riskiest tenth reaches less", "CONFIRMED", "The true hotel costs are unknown"),
        ("D12", "Does the model work on patterns it has not seen?", "New patterns are much worse", "pattern seen in training or not", "model", "validation", f"ROC-AUC {seen.roc_auc:.3f} on {int(seen.bookings):,} seen and {unseen.roc_auc:.3f} on {int(unseen.bookings):,} new patterns, {primary.roc_auc:.3f} overall",
         "Most validation patterns are new and ranking still works", "RULED OUT", "Pattern = identical values in all 15 inputs"),
        ("D13", "Would excluded columns help?", "They raise performance for the wrong reason", "one column added at a time", same, "cross-validation (RF average precision)",
         "; ".join(f"{c}: {ablation.loc[(f'E. B + {c}', RF), 'cv_average_precision']:.3f}" for c in ("deposit_type", "country", "total_of_special_requests", "previous_cancellations")) + f"; approved set {ablation.loc[('B. All approved features (corrected)', RF), 'cv_average_precision']:.3f}",
         "The strongest ones are written or updated after the request", "CONFIRMED", "total_of_special_requests is partly legitimate but cannot be separated"),
    ]
    return pd.DataFrame(rows, columns=columns)


if __name__ == "__main__":
    comparison = before_after()
    comparison.to_csv(OUT / "before_after_comparison.csv", index=False)
    print(comparison[comparison.selected | (comparison.model == "Random Forest")][["version", "model", "cohort", "bookings", "precision", "recall", "roc_auc", "average_precision", "cost_per_1000", "never_flag_cost_per_1000", "saving"]].round(4).to_string())
    table = diagnostics()
    table.to_csv(OUT / "diagnostic_experiments.csv", index=False)
    print(table[["id", "result", "conclusion"]].to_string())
